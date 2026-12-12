// ClipMic APO offline test host (GPLv3, derived from Onion Board testhost.cpp)
// Loads clipmic_apo.dll via DllGetClassObject and runs APOProcess on synthetic mic blocks
// without touching Windows audio drivers or registry.
//
// Modes (positional usage is unchanged):
//   testhost <clipmic_apo.dll> <out.f32> <rate> <channels> [blocks]
//   testhost <clipmic_apo.dll> --tap-verify
//
// --tap-verify proves the dry mic tap (mic_tap_ring.bin) is captured BEFORE MODE_REPLACE
// mutates the buffer: the output carries the injected 1000 Hz replacement signal while the
// tap contains the untouched 440 Hz input (zero feedback).

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <objbase.h>
#include <mmreg.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

typedef enum { BUFFER_INVALID = 0, BUFFER_VALID = 1, BUFFER_SILENT = 2 } APO_BUFFER_FLAGS;
struct APO_CONNECTION_PROPERTY { UINT_PTR pBuffer; UINT32 u32ValidFrameCount;
                                 APO_BUFFER_FLAGS u32BufferFlags; UINT32 u32Signature; };
struct IAudioMediaType;
struct APO_CONNECTION_DESCRIPTOR { int Type; UINT_PTR pBuffer; UINT32 u32MaxFrameCount;
                                   IAudioMediaType *pFormat; UINT32 u32Signature; };
struct IAudioMediaType : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE IsCompressedFormat(BOOL *) = 0;
    virtual HRESULT STDMETHODCALLTYPE IsEqual(IAudioMediaType *, DWORD *) = 0;
    virtual const WAVEFORMATEX *STDMETHODCALLTYPE GetAudioFormat() = 0;
    virtual HRESULT STDMETHODCALLTYPE GetUncompressedAudioFormat(void *) = 0;
};
struct IAudioProcessingObjectRT : public IUnknown {
    virtual void STDMETHODCALLTYPE APOProcess(UINT32, APO_CONNECTION_PROPERTY **, UINT32,
                                              APO_CONNECTION_PROPERTY **) = 0;
    virtual UINT32 STDMETHODCALLTYPE CalcInputFrames(UINT32) = 0;
    virtual UINT32 STDMETHODCALLTYPE CalcOutputFrames(UINT32) = 0;
};
struct IAudioProcessingObjectConfiguration : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE LockForProcess(UINT32, APO_CONNECTION_DESCRIPTOR **, UINT32,
                                                     APO_CONNECTION_DESCRIPTOR **) = 0;
    virtual HRESULT STDMETHODCALLTYPE UnlockForProcess() = 0;
};
struct IAudioProcessingObject : public IUnknown {
    virtual HRESULT STDMETHODCALLTYPE Reset() = 0;
    virtual HRESULT STDMETHODCALLTYPE GetLatency(LONGLONG *) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetRegistrationProperties(void **) = 0;
    virtual HRESULT STDMETHODCALLTYPE Initialize(UINT32, BYTE *) = 0;
    virtual HRESULT STDMETHODCALLTYPE IsInputFormatSupported(IAudioMediaType *, IAudioMediaType *,
                                                             IAudioMediaType **) = 0;
    virtual HRESULT STDMETHODCALLTYPE IsOutputFormatSupported(IAudioMediaType *, IAudioMediaType *,
                                                              IAudioMediaType **) = 0;
    virtual HRESULT STDMETHODCALLTYPE GetInputChannelCount(UINT32 *) = 0;
};

static const IID IID_APO = {0xfd7f2b29, 0x24d0, 0x4b5c, {0xb1, 0x77, 0x59, 0x2c, 0x39, 0xf9, 0xca, 0x10}};
static const IID IID_RT  = {0x9e1d6a6d, 0xddbc, 0x4e95, {0xa4, 0xc7, 0xad, 0x64, 0xba, 0x37, 0x84, 0x6c}};
static const IID IID_CFG = {0x0e5ed805, 0xaba6, 0x49c3, {0x8f, 0x9a, 0x2b, 0x8c, 0x88, 0x9c, 0x4f, 0xa8}};
static const CLSID CLSID_ClipMicAPO = {0xa4e7b219, 0x8f3c, 0x4d6a, {0x9e, 0x12, 0x7b, 0x5c, 0x1d, 0x3f, 0x8a, 0x42}};

class MediaType : public IAudioMediaType {
public:
    WAVEFORMATEXTENSIBLE f;
    MediaType(UINT32 rate, UINT32 ch) {
        memset(&f, 0, sizeof f);
        f.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
        f.Format.nChannels = (WORD)ch;
        f.Format.nSamplesPerSec = rate;
        f.Format.wBitsPerSample = 32;
        f.Format.nBlockAlign = (WORD)(4 * ch);
        f.Format.nAvgBytesPerSec = rate * 4 * ch;
        f.Format.cbSize = 22;
        f.Samples.wValidBitsPerSample = 32;
        f.SubFormat = {0x00000003u, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71}};
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID, void **p) override { *p = NULL; return E_NOINTERFACE; }
    ULONG STDMETHODCALLTYPE AddRef() override { return 2; }
    ULONG STDMETHODCALLTYPE Release() override { return 1; }
    HRESULT STDMETHODCALLTYPE IsCompressedFormat(BOOL *c) override { *c = FALSE; return S_OK; }
    HRESULT STDMETHODCALLTYPE IsEqual(IAudioMediaType *, DWORD *) override { return E_NOTIMPL; }
    const WAVEFORMATEX *STDMETHODCALLTYPE GetAudioFormat() override { return &f.Format; }
    HRESULT STDMETHODCALLTYPE GetUncompressedAudioFormat(void *) override { return E_NOTIMPL; }
};

class Outer : public IUnknown {
public:
    IUnknown *inner = NULL;
    LONG ref = 1;
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void **p) override {
        if (IsEqualIID(riid, IID_IUnknown)) { *p = this; AddRef(); return S_OK; }
        return inner->QueryInterface(riid, p);
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return InterlockedIncrement(&ref); }
    ULONG STDMETHODCALLTYPE Release() override { return InterlockedDecrement(&ref); }
};

typedef HRESULT(STDAPICALLTYPE *GetClassObjectFn)(REFCLSID, REFIID, void **);

// ------------------------------------------------------------------ Shared layouts (must match clipmic_apo.cpp)
static const uint32_t RING_MAGIC_ = 0x434D5043;  // "CPMC"
static const uint32_t RING_VERSION_ = 1;
static const uint32_t RING_HEADER_BYTES_ = 4096;
static const uint32_t RING_CAPACITY_ = 65536;

static const uint32_t TAP_MAGIC_ = 0x434D4D54;   // "CMMT"
static const uint32_t TAP_VERSION_ = 1;
static const uint32_t TAP_HEADER_BYTES_ = 4096;
static const uint32_t TAP_CAPACITY_ = 65536;
static const uint32_t TAP_EFFECT_VERSION_ = 2;

static const double PI_D = 3.14159265358979323846;

#pragma pack(push, 1)
struct RingHeaderT {
    uint32_t magic;                  // 0
    uint32_t version;                // 4
    uint32_t rate;                   // 8
    uint32_t capacity;               // 12
    volatile uint64_t write_pos;     // 16
    volatile uint64_t board_tick;    // 24
    volatile uint32_t enabled;       // 32
    volatile uint32_t mode;          // 36
    volatile float gain;             // 40
    volatile float mic_gain;         // 44
    volatile uint32_t lead;          // 48
    volatile uint32_t effect_version;// 52
    uint32_t board_pid;              // 56
    uint32_t pad0;                   // 60
};

struct MicTapHeaderT {
    uint32_t magic;                  // 0
    uint32_t version;                // 4
    uint32_t capacity;               // 8
    volatile uint32_t rate;          // 12
    volatile uint64_t write_pos;     // 16
    volatile uint64_t apo_tick;      // 24
    volatile uint64_t reader_tick;   // 32
    volatile LONG owner;             // 40
    volatile uint32_t channels;      // 44
    volatile uint32_t effect_ver;    // 48
    uint32_t pad0;                   // 52
    volatile uint64_t blocks;        // 56
};
#pragma pack(pop)

static_assert(sizeof(RingHeaderT) == 64, "RingHeaderT layout mismatch");
static_assert(sizeof(MicTapHeaderT) == 64, "MicTapHeaderT layout mismatch");

static bool ensureDir(const wchar_t *path) {
    if (CreateDirectoryW(path, NULL)) return true;
    return GetLastError() == ERROR_ALREADY_EXISTS;
}

static bool writeAllBytes(const wchar_t *path, const void *data, size_t bytes) {
    HANDLE h = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return false;
    const BYTE *p = (const BYTE *)data;
    size_t left = bytes;
    bool ok = true;
    while (left) {
        DWORD chunk = (DWORD)(left > (size_t)(1u << 20) ? (size_t)(1u << 20) : left);
        DWORD wrote = 0;
        if (!WriteFile(h, p, chunk, &wrote, NULL) || wrote == 0) { ok = false; break; }
        p += wrote;
        left -= wrote;
    }
    CloseHandle(h);
    return ok;
}

// Normalised amplitude of `freq` in `mono` (1.0 for a unit sine of the same frequency).
static double toneAmplitude(const float *mono, size_t n, double freq, double rate, double startFrame) {
    double sums = 0.0, sumc = 0.0, ss = 0.0, cc = 0.0;
    for (size_t i = 0; i < n; i++) {
        double phase = 2.0 * PI_D * freq * (startFrame + (double)i) / rate;
        double s = sin(phase), c = cos(phase);
        double y = (double)mono[i];
        sums += y * s;
        sumc += y * c;
        ss += s * s;
        cc += c * c;
    }
    if (ss <= 0.0 || cc <= 0.0) return 0.0;
    double as = sums / ss, ac = sumc / cc;
    return sqrt(as * as + ac * ac);
}

// ------------------------------------------------------------------ --tap-verify
static int runTapVerify(const char *dllPath) {
    const UINT32 rate = 48000;
    const UINT32 ch = 2;
    const UINT32 blockFrames = rate / 100;  // 10 ms
    const int blocks = 20;
    const double ringHz = 1000.0;
    const double dryHz = 440.0;
    const double leadFrames = 0.04 * (double)rate;  // LEAD_DEFAULT_S * rate
    const size_t totalFrames = (size_t)blocks * blockFrames;
    const double ringStart = 48000.0 - leadFrames;   // first ring frame the APO reads

    int result = 1;
    wchar_t tempBase[MAX_PATH] = L"";
    wchar_t root[MAX_PATH] = L"";
    wchar_t clipDir[MAX_PATH] = L"";
    wchar_t pluginDir[MAX_PATH] = L"";
    wchar_t ringPath[MAX_PATH] = L"";
    wchar_t tapPath[MAX_PATH] = L"";
    wchar_t logPath[MAX_PATH] = L"";
    wchar_t origProgramData[1024] = L"";
    DWORD origLen = 0;
    bool envOverridden = false;

    HANDLE ringFile = INVALID_HANDLE_VALUE;
    HANDLE ringMap = NULL;
    HANDLE tapFile = INVALID_HANDLE_VALUE;
    HANDLE tapMap = NULL;
    RingHeaderT *ringView = NULL;
    MicTapHeaderT *tapView = NULL;

    const size_t ringBytes = (size_t)RING_HEADER_BYTES_ + (size_t)RING_CAPACITY_ * sizeof(float);
    const size_t tapBytes = (size_t)TAP_HEADER_BYTES_ + (size_t)TAP_CAPACITY_ * sizeof(float);
    BYTE *ringBytesBuf = NULL;
    BYTE *tapBytesBuf = NULL;
    float *ringData = NULL;
    RingHeaderT *rh = NULL;
    MicTapHeaderT *th = NULL;
    float *tapData = NULL;

    float *inBuf = NULL;
    float *outBuf = NULL;
    float *outMono = NULL;
    float *dryMono = NULL;

    HMODULE dll = NULL;
    GetClassObjectFn get = NULL;
    IClassFactory *cf = NULL;
    Outer outer;
    IUnknown *inner = NULL;
    IAudioProcessingObject *apo = NULL;
    IAudioProcessingObjectRT *rt = NULL;
    IAudioProcessingObjectConfiguration *cfg = NULL;
    BOOL comInit = FALSE;
    MediaType media(rate, ch);
    APO_CONNECTION_DESCRIPTOR inDesc;
    APO_CONNECTION_DESCRIPTOR outDesc;
    APO_CONNECTION_DESCRIPTOR *pIn = NULL;
    APO_CONNECTION_DESCRIPTOR *pOut = NULL;

    double amp1000 = 0.0, amp440 = 0.0, maxErr = 0.0, tapMaxErr = 0.0;
    size_t skip = blockFrames;
    size_t cmpFrames = totalFrames - skip;
    size_t tappedN = 0;
    uint64_t tapWP = 0;
    uint32_t tapRate = 0, tapVer = 0;
    bool ok = true;

    origLen = GetEnvironmentVariableW(L"ProgramData", origProgramData, 1024);
    DWORD tempLen = GetTempPathW(MAX_PATH, tempBase);
    if (!tempLen || tempLen >= MAX_PATH) {
        fprintf(stderr, "tap-verify: GetTempPathW failed (%lu)\n", (unsigned long)GetLastError());
        goto cleanup;
    }

    _snwprintf(root, MAX_PATH, L"%lsclipmic_tap_verify_%lu_%lu", tempBase,
               (unsigned long)GetCurrentProcessId(),
               (unsigned long)(GetTickCount64() & 0xffffffffu));
    root[MAX_PATH - 1] = 0;
    if (!ensureDir(root)) {
        fprintf(stderr, "tap-verify: cannot create temp dir %ls (error %lu)\n", root,
                (unsigned long)GetLastError());
        goto cleanup;
    }
    _snwprintf(clipDir, MAX_PATH, L"%ls\\ClipMic", root);
    clipDir[MAX_PATH - 1] = 0;
    _snwprintf(pluginDir, MAX_PATH, L"%ls\\MicPlugin", clipDir);
    pluginDir[MAX_PATH - 1] = 0;
    if (!ensureDir(clipDir) || !ensureDir(pluginDir)) {
        fprintf(stderr, "tap-verify: cannot create %ls\\ClipMic\\MicPlugin\n", root);
        goto cleanup;
    }
    _snwprintf(ringPath, MAX_PATH, L"%ls\\ring.bin", pluginDir);
    ringPath[MAX_PATH - 1] = 0;
    _snwprintf(tapPath, MAX_PATH, L"%ls\\mic_tap_ring.bin", pluginDir);
    tapPath[MAX_PATH - 1] = 0;

    ringBytesBuf = (BYTE *)calloc(ringBytes, 1);
    tapBytesBuf = (BYTE *)calloc(tapBytes, 1);
    inBuf = (float *)calloc((size_t)blockFrames * ch, sizeof(float));
    outBuf = (float *)calloc((size_t)blockFrames * ch, sizeof(float));
    outMono = (float *)calloc(totalFrames, sizeof(float));
    dryMono = (float *)calloc(totalFrames, sizeof(float));
    if (!ringBytesBuf || !tapBytesBuf || !inBuf || !outBuf || !outMono || !dryMono) {
        fprintf(stderr, "tap-verify: out of memory\n");
        goto cleanup;
    }

    rh = (RingHeaderT *)ringBytesBuf;
    rh->magic = RING_MAGIC_;
    rh->version = RING_VERSION_;
    rh->rate = rate;
    rh->capacity = RING_CAPACITY_;
    rh->write_pos = 48000;
    rh->board_tick = GetTickCount64();
    rh->enabled = 1;
    rh->mode = 1;  // MODE_REPLACE
    rh->gain = 1.0f;
    rh->mic_gain = 0.0f;
    rh->lead = 0;
    rh->effect_version = 0;
    rh->board_pid = 0;
    rh->pad0 = 0;
    ringData = (float *)(ringBytesBuf + RING_HEADER_BYTES_);
    for (UINT32 i = 0; i < RING_CAPACITY_; i++)
        ringData[i] = (float)sin(2.0 * PI_D * ringHz * (double)i / (double)rate);

    th = (MicTapHeaderT *)tapBytesBuf;
    th->magic = TAP_MAGIC_;
    th->version = TAP_VERSION_;
    th->capacity = TAP_CAPACITY_;
    th->rate = 0;
    th->write_pos = 0;
    th->apo_tick = 0;
    th->reader_tick = GetTickCount64();
    th->owner = 0;
    th->channels = 0;
    th->effect_ver = 0;
    th->pad0 = 0;
    th->blocks = 0;

    if (!writeAllBytes(ringPath, ringBytesBuf, ringBytes) ||
        !writeAllBytes(tapPath, tapBytesBuf, tapBytes)) {
        fprintf(stderr, "tap-verify: failed to write ring files under %ls\n", pluginDir);
        goto cleanup;
    }

    // Redirect ProgramData BEFORE loading the DLL so it never touches the real C:\ProgramData.
    envOverridden = SetEnvironmentVariableW(L"ProgramData", root) != 0;
    if (!envOverridden) {
        fprintf(stderr, "tap-verify: SetEnvironmentVariableW(ProgramData) failed\n");
        goto cleanup;
    }

    ringFile = CreateFileW(ringPath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    tapFile = CreateFileW(tapPath, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                          NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (ringFile == INVALID_HANDLE_VALUE || tapFile == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "tap-verify: cannot reopen ring files (error %lu)\n", (unsigned long)GetLastError());
        goto cleanup;
    }
    ringMap = CreateFileMappingW(ringFile, NULL, PAGE_READWRITE, 0, 0, NULL);
    tapMap = CreateFileMappingW(tapFile, NULL, PAGE_READWRITE, 0, 0, NULL);
    if (!ringMap || !tapMap) {
        fprintf(stderr, "tap-verify: CreateFileMapping failed (error %lu)\n", (unsigned long)GetLastError());
        goto cleanup;
    }
    ringView = (RingHeaderT *)MapViewOfFile(ringMap, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    tapView = (MicTapHeaderT *)MapViewOfFile(tapMap, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (!ringView || !tapView) {
        fprintf(stderr, "tap-verify: MapViewOfFile failed (error %lu)\n", (unsigned long)GetLastError());
        goto cleanup;
    }

    comInit = SUCCEEDED(CoInitializeEx(NULL, COINIT_MULTITHREADED));
    if (!comInit) {
        fprintf(stderr, "tap-verify: CoInitializeEx failed\n");
        goto cleanup;
    }
    {
        char fullDllPath[MAX_PATH];
        const char *loadPath = GetFullPathNameA(dllPath, MAX_PATH, fullDllPath, NULL) ? fullDllPath : dllPath;
        dll = LoadLibraryA(loadPath);
    }
    if (!dll) {
        fprintf(stderr, "tap-verify: LoadLibrary(%s) failed (error %lu)\n", dllPath,
                (unsigned long)GetLastError());
        goto cleanup;
    }
    get = (GetClassObjectFn)(void *)GetProcAddress(dll, "DllGetClassObject");
    if (!get || FAILED(get(CLSID_ClipMicAPO, IID_IClassFactory, (void **)&cf)) || !cf) {
        fprintf(stderr, "tap-verify: DllGetClassObject failed\n");
        goto cleanup;
    }
    if (FAILED(cf->CreateInstance(&outer, IID_IUnknown, (void **)&inner)) || !inner) {
        fprintf(stderr, "tap-verify: CreateInstance failed\n");
        goto cleanup;
    }
    outer.inner = inner;
    outer.QueryInterface(IID_APO, (void **)&apo);
    if (!apo) {
        fprintf(stderr, "tap-verify: IAudioProcessingObject unavailable\n");
        goto cleanup;
    }
    apo->QueryInterface(IID_RT, (void **)&rt);
    apo->QueryInterface(IID_CFG, (void **)&cfg);
    if (!rt || !cfg) {
        fprintf(stderr, "tap-verify: RT/Configuration interfaces unavailable\n");
        goto cleanup;
    }
    if (FAILED(apo->Initialize(0, NULL))) {
        fprintf(stderr, "tap-verify: Initialize failed\n");
        goto cleanup;
    }

    inDesc.Type = 1;
    inDesc.pBuffer = (UINT_PTR)inBuf;
    inDesc.u32MaxFrameCount = blockFrames;
    inDesc.pFormat = &media;
    inDesc.u32Signature = 0;
    outDesc = inDesc;
    outDesc.pBuffer = (UINT_PTR)outBuf;
    pIn = &inDesc;
    pOut = &outDesc;
    if (FAILED(cfg->LockForProcess(1, &pIn, 1, &pOut))) {
        fprintf(stderr, "tap-verify: LockForProcess failed\n");
        goto cleanup;
    }

    for (int b = 0; b < blocks; b++) {
        for (UINT32 i = 0; i < blockFrames; i++) {
            size_t frame = (size_t)b * blockFrames + i;
            float v = (float)sin(2.0 * PI_D * dryHz * (double)frame / (double)rate);
            dryMono[frame] = v;
            for (UINT32 c = 0; c < ch; c++) inBuf[(size_t)i * ch + c] = v;
        }
        memset(outBuf, 0, (size_t)blockFrames * ch * sizeof(float));
        ringView->write_pos = 48000u + (uint64_t)b * blockFrames;  // simulated live writer
        ringView->board_tick = GetTickCount64();
        APO_CONNECTION_PROPERTY inProp = {(UINT_PTR)inBuf, blockFrames, BUFFER_VALID, 0};
        APO_CONNECTION_PROPERTY outProp = {(UINT_PTR)outBuf, blockFrames, BUFFER_VALID, 0};
        APO_CONNECTION_PROPERTY *ip = &inProp, *op = &outProp;
        rt->APOProcess(1, &ip, 1, &op);
        for (UINT32 i = 0; i < blockFrames; i++)
            outMono[(size_t)b * blockFrames + i] = outBuf[(size_t)i * ch];
    }

    // (a) Output after ramp-in must be the 1000 Hz MODE_REPLACE signal, not the 440 Hz dry mic.
    amp1000 = toneAmplitude(outMono + skip, cmpFrames, ringHz, (double)rate, ringStart + (double)skip);
    amp440 = toneAmplitude(outMono + skip, cmpFrames, dryHz, (double)rate, ringStart + (double)skip);
    for (size_t i = skip; i < totalFrames; i++) {
        double e = fabs((double)outMono[i] - (double)ringData[(size_t)ringStart + i]);
        if (e > maxErr) maxErr = e;
    }

    // (b) Dry tap must hold >= 20 * 480 mono samples of the untouched 440 Hz mic signal.
    tapWP = tapView->write_pos;
    tapRate = tapView->rate;
    tapVer = tapView->effect_ver;
    tappedN = (size_t)(tapWP < (uint64_t)totalFrames ? tapWP : (uint64_t)totalFrames);
    tapData = (float *)((BYTE *)tapView + TAP_HEADER_BYTES_);
    for (size_t i = 0; i < tappedN; i++) {
        double e = fabs((double)tapData[i] - (double)dryMono[i]);
        if (e > tapMaxErr) tapMaxErr = e;
    }

    if (tapView->magic != TAP_MAGIC_ || tapView->version != TAP_VERSION_ ||
        tapView->capacity != TAP_CAPACITY_) {
        fprintf(stderr, "tap-verify FAIL: bad mic_tap_ring header "
                        "(magic %08lx, version %lu, capacity %lu)\n",
                (unsigned long)tapView->magic, (unsigned long)tapView->version,
                (unsigned long)tapView->capacity);
        ok = false;
    }
    if (amp1000 < 0.99) {
        fprintf(stderr, "tap-verify FAIL: 1000 Hz replacement correlation too low (%.4f)\n", amp1000);
        ok = false;
    }
    if (amp440 > 0.10) {
        fprintf(stderr, "tap-verify FAIL: unexpected 440 Hz energy in output (%.4f)\n", amp440);
        ok = false;
    }
    if (maxErr > 1e-3) {
        fprintf(stderr, "tap-verify FAIL: output != 1000 Hz replacement signal (max error %.3e)\n", maxErr);
        ok = false;
    }
    if (tapWP < (uint64_t)blocks * blockFrames) {
        fprintf(stderr, "tap-verify FAIL: dry tap captured only %llu samples (expected >= %llu)\n",
                (unsigned long long)tapWP, (unsigned long long)((uint64_t)blocks * blockFrames));
        ok = false;
    }
    if (tapRate != rate) {
        fprintf(stderr, "tap-verify FAIL: dry tap rate %u (expected %u)\n", (unsigned)tapRate,
                (unsigned)rate);
        ok = false;
    }
    if (tapVer != TAP_EFFECT_VERSION_) {
        fprintf(stderr, "tap-verify FAIL: dry tap effect_ver %u (expected %u)\n", (unsigned)tapVer,
                (unsigned)TAP_EFFECT_VERSION_);
        ok = false;
    }
    if (tapMaxErr >= 1e-4) {
        fprintf(stderr, "tap-verify FAIL: tapped signal != dry 440 Hz input (max error %.3e) - "
                        "MODE_REPLACE feedback detected\n", tapMaxErr);
        ok = false;
    }

    if (ok) {
        printf("tap-verify OK (%d blocks, %llu tap samples, rate %u, effect_ver %u, "
               "amp1000 %.4f, amp440 %.4f, out_err %.2e, tap_err %.2e)\n",
               blocks, (unsigned long long)tapWP, (unsigned)tapRate, (unsigned)tapVer,
               amp1000, amp440, maxErr, tapMaxErr);
        result = 0;
    }

cleanup:
    if (cfg) { cfg->Release(); cfg = NULL; }
    if (rt) { rt->Release(); rt = NULL; }
    if (apo) { apo->Release(); apo = NULL; }
    if (inner) { inner->Release(); inner = NULL; }
    if (cf) { cf->Release(); cf = NULL; }
    if (dll) { FreeLibrary(dll); dll = NULL; }
    if (comInit) { CoUninitialize(); comInit = FALSE; }

    if (ringView) { UnmapViewOfFile(ringView); ringView = NULL; }
    if (tapView) { UnmapViewOfFile(tapView); tapView = NULL; }
    if (ringMap) { CloseHandle(ringMap); ringMap = NULL; }
    if (tapMap) { CloseHandle(tapMap); tapMap = NULL; }
    if (ringFile != INVALID_HANDLE_VALUE) { CloseHandle(ringFile); ringFile = INVALID_HANDLE_VALUE; }
    if (tapFile != INVALID_HANDLE_VALUE) { CloseHandle(tapFile); tapFile = INVALID_HANDLE_VALUE; }

    if (envOverridden) {
        if (origLen > 0 && origLen < 1024) SetEnvironmentVariableW(L"ProgramData", origProgramData);
        else SetEnvironmentVariableW(L"ProgramData", NULL);
    }
    if (root[0]) {
        if (ringPath[0]) DeleteFileW(ringPath);
        if (tapPath[0]) DeleteFileW(tapPath);
        if (pluginDir[0]) {
            _snwprintf(logPath, MAX_PATH, L"%ls\\apo.log", pluginDir);
            logPath[MAX_PATH - 1] = 0;
            DeleteFileW(logPath);
            RemoveDirectoryW(pluginDir);
        }
        if (clipDir[0]) RemoveDirectoryW(clipDir);
        RemoveDirectoryW(root);
    }

    free(ringBytesBuf);
    free(tapBytesBuf);
    free(inBuf);
    free(outBuf);
    free(outMono);
    free(dryMono);
    return result;
}

int main(int argc, char **argv) {
    if (argc >= 3 && strcmp(argv[2], "--tap-verify") == 0) {
        return runTapVerify(argv[1]);
    }
    if (argc < 5) {
        fprintf(stderr, "usage: testhost <clipmic_apo.dll> <out.f32> <rate> <channels> [blocks]\n");
        fprintf(stderr, "       testhost <clipmic_apo.dll> --tap-verify\n");
        return 2;
    }
    UINT32 rate = (UINT32)atoi(argv[3]), ch = (UINT32)atoi(argv[4]);
    int blocks = argc > 5 ? atoi(argv[5]) : 20;
    CoInitializeEx(NULL, COINIT_MULTITHREADED);
    HMODULE dll = LoadLibraryA(argv[1]);
    if (!dll) { fprintf(stderr, "LoadLibrary failed\n"); return 1; }
    GetClassObjectFn get = (GetClassObjectFn)(void *)GetProcAddress(dll, "DllGetClassObject");
    IClassFactory *cf = NULL;
    if (!get || FAILED(get(CLSID_ClipMicAPO, IID_IClassFactory, (void **)&cf))) {
        fprintf(stderr, "DllGetClassObject failed\n");
        return 1;
    }
    Outer outer;
    IUnknown *inner = NULL;
    if (FAILED(cf->CreateInstance(&outer, IID_IUnknown, (void **)&inner))) {
        fprintf(stderr, "CreateInstance failed\n");
        return 1;
    }
    outer.inner = inner;
    IAudioProcessingObject *apo = NULL;
    IAudioProcessingObjectRT *rt = NULL;
    IAudioProcessingObjectConfiguration *cfg = NULL;
    outer.QueryInterface(IID_APO, (void **)&apo);
    apo->QueryInterface(IID_RT, (void **)&rt);
    apo->QueryInterface(IID_CFG, (void **)&cfg);
    if (!apo || !rt || !cfg || FAILED(apo->Initialize(0, NULL))) {
        fprintf(stderr, "Initialize failed\n");
        return 1;
    }
    UINT32 blockFrames = rate / 100;  // 10 ms
    MediaType mt(rate, ch);
    float *inBuf = (float *)calloc((size_t)blockFrames * ch, sizeof(float));
    float *outBuf = (float *)calloc((size_t)blockFrames * ch, sizeof(float));
    APO_CONNECTION_DESCRIPTOR inDesc = {1, (UINT_PTR)inBuf, blockFrames, &mt, 0};
    APO_CONNECTION_DESCRIPTOR outDesc = {1, (UINT_PTR)outBuf, blockFrames, &mt, 0};
    APO_CONNECTION_DESCRIPTOR *pIn = &inDesc, *pOut = &outDesc;
    if (FAILED(cfg->LockForProcess(1, &pIn, 1, &pOut))) {
        fprintf(stderr, "LockForProcess failed\n");
        return 1;
    }
    FILE *fp = fopen(argv[2], "wb");
    for (int b = 0; b < blocks; b++) {
        memset(inBuf, 0, (size_t)blockFrames * ch * sizeof(float));
        APO_CONNECTION_PROPERTY inProp = {(UINT_PTR)inBuf, blockFrames, BUFFER_SILENT, 0};
        APO_CONNECTION_PROPERTY outProp = {(UINT_PTR)outBuf, blockFrames, BUFFER_SILENT, 0};
        APO_CONNECTION_PROPERTY *ip = &inProp, *op = &outProp;
        rt->APOProcess(1, &ip, 1, &op);
        if (fp) fwrite(outBuf, sizeof(float), (size_t)blockFrames * ch, fp);
        Sleep(10);
    }
    if (fp) fclose(fp);
    cfg->UnlockForProcess();
    cfg->Release();
    rt->Release();
    apo->Release();
    inner->Release();
    cf->Release();
    free(inBuf);
    free(outBuf);
    FreeLibrary(dll);
    CoUninitialize();
    printf("testhost OK (%d blocks)\n", blocks);
    return 0;
}
