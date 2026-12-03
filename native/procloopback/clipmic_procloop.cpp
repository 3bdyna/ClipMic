// ClipMic Per-Process Audio Loopback Helper DLL
// Uses Windows 10 (19041+/20348+) / Windows 11 ActivateAudioInterfaceAsync with
// VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK to capture a target process tree's audio
// independently of endpoint master volume, mute state, or output speaker/TV.

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <objbase.h>
#include <mmreg.h>
#include <ks.h>
#include <ksmedia.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <propidl.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// Process loopback activation constants/structs (guarded for MinGW header compatibility)
#ifndef VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK
static const wchar_t kVirtualAudioDeviceProcessLoopback[] = L"VAD\\Process_Loopback";
#define VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK kVirtualAudioDeviceProcessLoopback
#endif

#ifndef AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
#define AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM 0x80000000
#endif
#ifndef AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
#define AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY 0x08000000
#endif

namespace {

// Local definitions matching Windows SDK audioclientactivationparams.h
enum CM_AUDIOCLIENT_ACTIVATION_TYPE : uint32_t {
    CM_AUDIOCLIENT_ACTIVATION_TYPE_DEFAULT = 0,
    CM_AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK = 1,
};

enum CM_PROCESS_LOOPBACK_MODE : uint32_t {
    CM_PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE = 0,
    CM_PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE = 1,
};

struct CM_AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
    DWORD TargetProcessId;
    CM_PROCESS_LOOPBACK_MODE ProcessLoopbackMode;
};

struct CM_AUDIOCLIENT_ACTIVATION_PARAMS {
    CM_AUDIOCLIENT_ACTIVATION_TYPE ActivationType;
    union {
        CM_AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS ProcessLoopbackParams;
    };
};

// Standard Windows GUIDs (defined locally so we don't depend on extra SDK libs)
static const GUID kIID_IAudioClient =
    {0x1CB9AD4C, 0xDBFA, 0x4C32, {0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2}};
static const GUID kIID_IAudioCaptureClient =
    {0xC8ADBD64, 0xE71E, 0x48A0, {0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17}};
static const GUID kIID_IActivateAudioInterfaceCompletionHandler =
    {0x41D949AB, 0x9862, 0x444A, {0x80, 0xF6, 0xC2, 0x61, 0x33, 0x4D, 0xA5, 0xEB}};
static const GUID kIID_IAgileObject =
    {0x94EA2B94, 0xE9CC, 0x49E0, {0xC0, 0xFF, 0xEE, 0x64, 0xCA, 0x8F, 0x5B, 0x90}};
static const GUID kKSDATAFORMAT_SUBTYPE_IEEE_FLOAT =
    {0x00000003, 0x0000, 0x0010, {0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71}};
static const CLSID kCLSID_MMDeviceEnumerator =
    {0xBCDE0395, 0xE52F, 0x467C, {0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E}};
static const IID kIID_IMMDeviceEnumerator =
    {0xA95664D2, 0x9614, 0x4F35, {0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6}};

typedef HRESULT(WINAPI* PFN_ActivateAudioInterfaceAsync)(
    LPCWSTR deviceInterfacePath,
    REFIID riid,
    PROPVARIANT* activationParams,
    IActivateAudioInterfaceCompletionHandler* completionHandler,
    IActivateAudioInterfaceAsyncOperation** activationOperation);

static PFN_ActivateAudioInterfaceAsync GetActivateAudioInterfaceAsync() {
    static std::atomic<PFN_ActivateAudioInterfaceAsync> s_fn{nullptr};
    static std::atomic<bool> s_checked{false};
    if (!s_checked.load(std::memory_order_acquire)) {
        HMODULE mod = LoadLibraryW(L"mmdevapi.dll");
        PFN_ActivateAudioInterfaceAsync fn = nullptr;
        if (mod) {
            FARPROC raw = GetProcAddress(mod, "ActivateAudioInterfaceAsync");
            fn = reinterpret_cast<PFN_ActivateAudioInterfaceAsync>(
                reinterpret_cast<void*>(raw));
        }
        s_fn.store(fn, std::memory_order_relaxed);
        s_checked.store(true, std::memory_order_release);
    }
    return s_fn.load(std::memory_order_relaxed);
}

static int64_t QueryQpc() {
    LARGE_INTEGER li{};
    QueryPerformanceCounter(&li);
    return static_cast<int64_t>(li.QuadPart);
}

static int64_t QueryQpcFreq() {
    static int64_t s_freq = []() {
        LARGE_INTEGER li{};
        QueryPerformanceFrequency(&li);
        return li.QuadPart > 0 ? static_cast<int64_t>(li.QuadPart) : 10000000LL;
    }();
    return s_freq;
}

class ActivationHandler final : public IActivateAudioInterfaceCompletionHandler {
public:
    ActivationHandler()
        : ref_count_(1),
          done_event_(CreateEventW(nullptr, TRUE, FALSE, nullptr)),
          activate_hr_(E_FAIL),
          audio_client_(nullptr) {}

    ~ActivationHandler() {
        if (audio_client_) {
            audio_client_->Release();
            audio_client_ = nullptr;
        }
        if (done_event_) {
            CloseHandle(done_event_);
            done_event_ = nullptr;
        }
    }

    // IUnknown
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (!ppv) return E_POINTER;
        *ppv = nullptr;
        if (IsEqualIID(riid, IID_IUnknown) ||
            IsEqualIID(riid, kIID_IActivateAudioInterfaceCompletionHandler) ||
            IsEqualIID(riid, kIID_IAgileObject)) {
            *ppv = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
            AddRef();
            return S_OK;
        }
        return E_NOINTERFACE;
    }

    ULONG STDMETHODCALLTYPE AddRef() override {
        return static_cast<ULONG>(InterlockedIncrement(&ref_count_));
    }

    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = static_cast<ULONG>(InterlockedDecrement(&ref_count_));
        if (r == 0) {
            delete this;
        }
        return r;
    }

    // IActivateAudioInterfaceCompletionHandler
    HRESULT STDMETHODCALLTYPE ActivateCompleted(
        IActivateAudioInterfaceAsyncOperation* operation) override {
        HRESULT hr_act = E_FAIL;
        IUnknown* unk = nullptr;
        HRESULT hr = operation ? operation->GetActivateResult(&hr_act, &unk) : E_POINTER;
        if (SUCCEEDED(hr) && SUCCEEDED(hr_act) && unk) {
            IAudioClient* client = nullptr;
            hr_act = unk->QueryInterface(kIID_IAudioClient, reinterpret_cast<void**>(&client));
            if (SUCCEEDED(hr_act) && client) {
                audio_client_ = client;
            }
        } else if (FAILED(hr)) {
            hr_act = hr;
        }
        if (unk) {
            unk->Release();
        }
        activate_hr_ = hr_act;
        if (done_event_) {
            SetEvent(done_event_);
        }
        return S_OK;
    }

    HRESULT WaitAndTake(IAudioClient** out_client, DWORD timeout_ms = 3000) {
        if (!done_event_) return E_HANDLE;
        DWORD wr = WaitForSingleObject(done_event_, timeout_ms);
        if (wr != WAIT_OBJECT_0) {
            return HRESULT_FROM_WIN32(ERROR_TIMEOUT);
        }
        if (SUCCEEDED(activate_hr_) && audio_client_) {
            *out_client = audio_client_;
            audio_client_ = nullptr;
        }
        return activate_hr_;
    }

private:
    LONG ref_count_;
    HANDLE done_event_;
    HRESULT activate_hr_;
    IAudioClient* audio_client_;
};

static HRESULT ActivateProcessLoopbackClient(DWORD pid, IAudioClient** out_client) {
    *out_client = nullptr;
    auto fn = GetActivateAudioInterfaceAsync();
    if (!fn) {
        return HRESULT_FROM_WIN32(ERROR_PROC_NOT_FOUND);
    }

    CM_AUDIOCLIENT_ACTIVATION_PARAMS params{};
    params.ActivationType = CM_AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
    params.ProcessLoopbackParams.TargetProcessId = pid;
    params.ProcessLoopbackParams.ProcessLoopbackMode =
        CM_PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;

    PROPVARIANT pv{};
    pv.vt = VT_BLOB;
    pv.blob.cbSize = sizeof(params);
    pv.blob.pBlobData = reinterpret_cast<BYTE*>(&params);

    ActivationHandler* handler = new ActivationHandler();
    IActivateAudioInterfaceAsyncOperation* op = nullptr;
    HRESULT hr = fn(
        VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
        kIID_IAudioClient,
        &pv,
        handler,
        &op);
    if (SUCCEEDED(hr)) {
        hr = handler->WaitAndTake(out_client, 3000);
    }
    if (op) {
        op->Release();
    }
    handler->Release();
    return hr;
}

static constexpr uint32_t kSampleRate = 48000;
static constexpr uint32_t kChannels = 2;
static constexpr uint32_t kMaxDurationSeconds = 180;

static uint32_t ClampCapacityFrames(double duration_s) {
    double clamped_s = duration_s;
    if (clamped_s < 1.0) clamped_s = 1.0;
    if (clamped_s > static_cast<double>(kMaxDurationSeconds)) {
        clamped_s = static_cast<double>(kMaxDurationSeconds);
    }
    uint32_t cap = static_cast<uint32_t>(std::llround(clamped_s * static_cast<double>(kSampleRate)));
    constexpr uint32_t kMaxCap = kMaxDurationSeconds * kSampleRate;
    if (cap < kSampleRate) cap = kSampleRate;
    if (cap > kMaxCap) cap = kMaxCap;
    return cap;
}

static inline int16_t FloatToInt16(float s) {
    if (!(s == s)) return 0;  // NaN guard
    if (s >= 1.0f) return 32767;
    if (s <= -1.0f) return -32768;
    return static_cast<int16_t>(std::lrintf(s * 32767.0f));
}

static inline void ConvertFloatToInt16(int16_t* dst, const float* src, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        dst[i] = FloatToInt16(src[i]);
    }
}

enum SessionKind : uint32_t {
    SESSION_PROCLOOP = 0,
    SESSION_DEVICE_LOOPBACK = 1,
    SESSION_MIC_CAPTURE = 2,
};

struct ProcLoopSession {
    SessionKind kind = SESSION_PROCLOOP;
    DWORD pid = 0;
    std::wstring endpoint_id;
    uint32_t role = 0;  // 0=eConsole, 2=eCommunications
    uint32_t capacity_frames = 0;
    std::vector<int16_t> ring;  // capacity_frames * 2 interleaved stereo int16
    uint32_t write_pos = 0;
    uint32_t filled = 0;
    int64_t last_write_qpc = 0;
    std::mutex buf_mtx;

    std::atomic<int64_t> last_signal_qpc{0};
    std::atomic<bool> running{false};
    std::atomic<int32_t> last_hr{S_OK};

    HANDLE stop_event = nullptr;
    HANDLE ready_event = nullptr;
    HANDLE init_done_event = nullptr;
    HANDLE thread = nullptr;
    HRESULT init_hr = E_FAIL;

    void WriteFramesFloatLocked(const float* stereo, uint32_t count) {
        if (count == 0 || capacity_frames == 0) return;
        if (count >= capacity_frames) {
            const float* tail = stereo + static_cast<size_t>(count - capacity_frames) * kChannels;
            ConvertFloatToInt16(ring.data(), tail, static_cast<size_t>(capacity_frames) * kChannels);
            write_pos = 0;
            filled = capacity_frames;
            return;
        }
        uint32_t first = capacity_frames - write_pos;
        if (first > count) first = count;
        ConvertFloatToInt16(
            ring.data() + static_cast<size_t>(write_pos) * kChannels,
            stereo,
            static_cast<size_t>(first) * kChannels);
        if (first < count) {
            uint32_t rem = count - first;
            ConvertFloatToInt16(
                ring.data(),
                stereo + static_cast<size_t>(first) * kChannels,
                static_cast<size_t>(rem) * kChannels);
        }
        write_pos = (write_pos + count) % capacity_frames;
        filled = (filled + count > capacity_frames) ? capacity_frames : (filled + count);
    }

    void WriteFramesInt16Locked(const int16_t* stereo, uint32_t count) {
        if (count == 0 || capacity_frames == 0) return;
        if (count >= capacity_frames) {
            const int16_t* tail = stereo + static_cast<size_t>(count - capacity_frames) * kChannels;
            std::memcpy(ring.data(), tail, static_cast<size_t>(capacity_frames) * kChannels * sizeof(int16_t));
            write_pos = 0;
            filled = capacity_frames;
            return;
        }
        uint32_t first = capacity_frames - write_pos;
        if (first > count) first = count;
        std::memcpy(
            ring.data() + static_cast<size_t>(write_pos) * kChannels,
            stereo,
            static_cast<size_t>(first) * kChannels * sizeof(int16_t));
        if (first < count) {
            uint32_t rem = count - first;
            std::memcpy(
                ring.data(),
                stereo + static_cast<size_t>(first) * kChannels,
                static_cast<size_t>(rem) * kChannels * sizeof(int16_t));
        }
        write_pos = (write_pos + count) % capacity_frames;
        filled = (filled + count > capacity_frames) ? capacity_frames : (filled + count);
    }

    void WriteSilenceLocked(uint32_t count) {
        if (count == 0 || capacity_frames == 0) return;
        if (count >= capacity_frames) {
            std::memset(ring.data(), 0, static_cast<size_t>(capacity_frames) * kChannels * sizeof(int16_t));
            write_pos = 0;
            filled = capacity_frames;
            return;
        }
        uint32_t first = capacity_frames - write_pos;
        if (first > count) first = count;
        std::memset(
            ring.data() + static_cast<size_t>(write_pos) * kChannels,
            0,
            static_cast<size_t>(first) * kChannels * sizeof(int16_t));
        if (first < count) {
            uint32_t rem = count - first;
            std::memset(ring.data(), 0, static_cast<size_t>(rem) * kChannels * sizeof(int16_t));
        }
        write_pos = (write_pos + count) % capacity_frames;
        filled = (filled + count > capacity_frames) ? capacity_frames : (filled + count);
    }

    void PadTrueGapLocked(int64_t end_qpc, uint32_t incoming_frames, int64_t threshold_ms) {
        if (capacity_frames == 0) return;
        int64_t freq = QueryQpcFreq();
        int64_t chunk_qpc = (static_cast<int64_t>(incoming_frames) * freq) / kSampleRate;
        int64_t chunk_start_qpc = end_qpc - chunk_qpc;
        if (last_write_qpc <= 0) {
            last_write_qpc = chunk_start_qpc;
            return;
        }
        if (chunk_start_qpc <= last_write_qpc) {
            return;
        }
        double gap_s = static_cast<double>(chunk_start_qpc - last_write_qpc) / static_cast<double>(freq);
        if (gap_s * 1000.0 < static_cast<double>(threshold_ms)) {
            return;
        }
        double frames_d = gap_s * static_cast<double>(kSampleRate);
        uint32_t pad_frames = (frames_d >= static_cast<double>(capacity_frames))
            ? capacity_frames
            : static_cast<uint32_t>(frames_d);
        if (pad_frames > 0) {
            WriteSilenceLocked(pad_frames);
            last_write_qpc += (static_cast<int64_t>(pad_frames) * freq) / kSampleRate;
        }
    }

    void PadIdleGapLocked(int64_t now_qpc, int64_t trigger_ms, int64_t cushion_ms) {
        if (last_write_qpc <= 0 || now_qpc <= last_write_qpc || capacity_frames == 0) return;
        int64_t freq = QueryQpcFreq();
        double dt_ms = (static_cast<double>(now_qpc - last_write_qpc) * 1000.0) / static_cast<double>(freq);
        if (dt_ms < static_cast<double>(trigger_ms)) return;
        double pad_s = (dt_ms - static_cast<double>(cushion_ms)) / 1000.0;
        if (pad_s <= 0.0) return;
        double frames_d = pad_s * static_cast<double>(kSampleRate);
        uint32_t pad_frames = (frames_d >= static_cast<double>(capacity_frames))
            ? capacity_frames
            : static_cast<uint32_t>(frames_d);
        if (pad_frames > 0) {
            WriteSilenceLocked(pad_frames);
            last_write_qpc += (static_cast<int64_t>(pad_frames) * freq) / kSampleRate;
        }
    }
};

static HRESULT InitializeLoopbackClient(IAudioClient* client, bool* out_is_float) {
    // Attempt 1: WAVEFORMATEXTENSIBLE IEEE Float 48kHz stereo
    WAVEFORMATEXTENSIBLE wfxe{};
    wfxe.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    wfxe.Format.nChannels = kChannels;
    wfxe.Format.nSamplesPerSec = kSampleRate;
    wfxe.Format.wBitsPerSample = 32;
    wfxe.Format.nBlockAlign = (kChannels * 32) / 8;
    wfxe.Format.nAvgBytesPerSec = kSampleRate * wfxe.Format.nBlockAlign;
    wfxe.Format.cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX);
    wfxe.Samples.wValidBitsPerSample = 32;
    wfxe.dwChannelMask = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;
    wfxe.SubFormat = kKSDATAFORMAT_SUBTYPE_IEEE_FLOAT;

    DWORD base_flags = AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
    HRESULT hr = client->Initialize(
        AUDCLNT_SHAREMODE_SHARED,
        base_flags,
        0,
        0,
        reinterpret_cast<const WAVEFORMATEX*>(&wfxe),
        nullptr);
    if (SUCCEEDED(hr)) {
        *out_is_float = true;
        return S_OK;
    }

    // Attempt 2: Plain WAVE_FORMAT_IEEE_FLOAT 48kHz stereo
    WAVEFORMATEX wfx_f{};
    wfx_f.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
    wfx_f.nChannels = kChannels;
    wfx_f.nSamplesPerSec = kSampleRate;
    wfx_f.wBitsPerSample = 32;
    wfx_f.nBlockAlign = (kChannels * 32) / 8;
    wfx_f.nAvgBytesPerSec = kSampleRate * wfx_f.nBlockAlign;
    wfx_f.cbSize = 0;

    hr = client->Initialize(
        AUDCLNT_SHAREMODE_SHARED,
        base_flags,
        0,
        0,
        &wfx_f,
        nullptr);
    if (SUCCEEDED(hr)) {
        *out_is_float = true;
        return S_OK;
    }

    // Attempt 3: Plain 16-bit PCM 48kHz stereo (matches Microsoft's official ApplicationLoopback sample)
    WAVEFORMATEX wfx_pcm{};
    wfx_pcm.wFormatTag = WAVE_FORMAT_PCM;
    wfx_pcm.nChannels = kChannels;
    wfx_pcm.nSamplesPerSec = kSampleRate;
    wfx_pcm.wBitsPerSample = 16;
    wfx_pcm.nBlockAlign = (kChannels * 16) / 8;
    wfx_pcm.nAvgBytesPerSec = kSampleRate * wfx_pcm.nBlockAlign;
    wfx_pcm.cbSize = 0;

    hr = client->Initialize(
        AUDCLNT_SHAREMODE_SHARED,
        base_flags,
        0,
        0,
        &wfx_pcm,
        nullptr);
    if (SUCCEEDED(hr)) {
        *out_is_float = false;
        return S_OK;
    }
    return hr;
}

static HRESULT ActivateEndpointAudioClient(
    bool is_capture,
    const std::wstring& endpoint_id,
    uint32_t role,
    IAudioClient** out_client) {
    *out_client = nullptr;
    IMMDeviceEnumerator* enumerator = nullptr;
    HRESULT hr = CoCreateInstance(
        kCLSID_MMDeviceEnumerator,
        nullptr,
        CLSCTX_ALL,
        kIID_IMMDeviceEnumerator,
        reinterpret_cast<void**>(&enumerator));
    if (FAILED(hr) || !enumerator) {
        return FAILED(hr) ? hr : E_FAIL;
    }

    IMMDevice* dev = nullptr;
    if (!endpoint_id.empty()) {
        hr = enumerator->GetDevice(endpoint_id.c_str(), &dev);
    } else {
        EDataFlow flow = is_capture ? eCapture : eRender;
        ERole erole = (role == 2) ? eCommunications : (role == 1 ? eMultimedia : eConsole);
        hr = enumerator->GetDefaultAudioEndpoint(flow, erole, &dev);
    }
    enumerator->Release();
    if (FAILED(hr) || !dev) {
        return FAILED(hr) ? hr : E_FAIL;
    }

    hr = dev->Activate(kIID_IAudioClient, CLSCTX_ALL, nullptr, reinterpret_cast<void**>(out_client));
    dev->Release();
    return hr;
}

static HRESULT InitializeEndpointClient(
    IAudioClient* client,
    bool is_loopback,
    bool* out_is_float) {
    DWORD base_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK |
                       AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM |
                       AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    if (is_loopback) {
        base_flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
    }

    // Attempt 1: WAVEFORMATEXTENSIBLE IEEE Float 48kHz stereo with Windows autoconvert
    WAVEFORMATEXTENSIBLE wfxe{};
    wfxe.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
    wfxe.Format.nChannels = kChannels;
    wfxe.Format.nSamplesPerSec = kSampleRate;
    wfxe.Format.wBitsPerSample = 32;
    wfxe.Format.nBlockAlign = (kChannels * 32) / 8;
    wfxe.Format.nAvgBytesPerSec = kSampleRate * wfxe.Format.nBlockAlign;
    wfxe.Format.cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX);
    wfxe.Samples.wValidBitsPerSample = 32;
    wfxe.dwChannelMask = SPEAKER_FRONT_LEFT | SPEAKER_FRONT_RIGHT;
    wfxe.SubFormat = kKSDATAFORMAT_SUBTYPE_IEEE_FLOAT;

    HRESULT hr = client->Initialize(
        AUDCLNT_SHAREMODE_SHARED,
        base_flags,
        0,
        0,
        reinterpret_cast<const WAVEFORMATEX*>(&wfxe),
        nullptr);
    if (SUCCEEDED(hr)) {
        *out_is_float = true;
        return S_OK;
    }

    // Attempt 2: Plain 16-bit PCM 48kHz stereo with autoconvert
    WAVEFORMATEX wfx_pcm{};
    wfx_pcm.wFormatTag = WAVE_FORMAT_PCM;
    wfx_pcm.nChannels = kChannels;
    wfx_pcm.nSamplesPerSec = kSampleRate;
    wfx_pcm.wBitsPerSample = 16;
    wfx_pcm.nBlockAlign = (kChannels * 16) / 8;
    wfx_pcm.nAvgBytesPerSec = kSampleRate * wfx_pcm.nBlockAlign;
    wfx_pcm.cbSize = 0;

    hr = client->Initialize(
        AUDCLNT_SHAREMODE_SHARED,
        base_flags,
        0,
        0,
        &wfx_pcm,
        nullptr);
    if (SUCCEEDED(hr)) {
        *out_is_float = false;
        return S_OK;
    }
    return hr;
}

static DWORD WINAPI CaptureThreadProc(LPVOID param) {
    auto* sess = reinterpret_cast<ProcLoopSession*>(param);
    HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    bool com_inited = SUCCEEDED(hr_com);

    IAudioClient* client = nullptr;
    IAudioCaptureClient* capture = nullptr;
    bool is_float = true;

    HRESULT hr = E_FAIL;
    if (sess->kind == SESSION_PROCLOOP) {
        hr = ActivateProcessLoopbackClient(sess->pid, &client);
        if (SUCCEEDED(hr) && client) {
            hr = InitializeLoopbackClient(client, &is_float);
        }
    } else {
        bool is_capture = (sess->kind == SESSION_MIC_CAPTURE);
        hr = ActivateEndpointAudioClient(is_capture, sess->endpoint_id, sess->role, &client);
        if (SUCCEEDED(hr) && client) {
            hr = InitializeEndpointClient(client, !is_capture, &is_float);
        }
    }
    if (SUCCEEDED(hr) && client) {
        hr = client->SetEventHandle(sess->ready_event);
    }
    if (SUCCEEDED(hr) && client) {
        hr = client->GetService(kIID_IAudioCaptureClient, reinterpret_cast<void**>(&capture));
    }
    if (SUCCEEDED(hr) && client) {
        hr = client->Start();
    }

    sess->init_hr = hr;
    sess->last_hr.store(static_cast<int32_t>(hr), std::memory_order_relaxed);
    if (SUCCEEDED(hr)) {
        {
            std::lock_guard<std::mutex> lk(sess->buf_mtx);
            sess->last_write_qpc = QueryQpc();
        }
        sess->running.store(true, std::memory_order_release);
    }
    SetEvent(sess->init_done_event);

    if (SUCCEEDED(hr) && client && capture) {
        HANDLE events[2] = {sess->stop_event, sess->ready_event};
        uint32_t timeout_ticks = 0;

        while (true) {
            DWORD wr = WaitForMultipleObjects(2, events, FALSE, 25);
            if (wr == WAIT_OBJECT_0) {
                break;
            }
            if (wr == WAIT_TIMEOUT) {
                // Keep timeline advancing with silence only after a genuine stream pause (>200ms),
                // leaving a 100ms cushion so in-flight WASAPI packets are never preceded by fake silence.
                {
                    std::lock_guard<std::mutex> lk(sess->buf_mtx);
                    sess->PadIdleGapLocked(QueryQpc(), 200, 100);
                }
                // Periodically probe WASAPI so Audiosrv restarts / device invalidations
                // exit immediately instead of padding silence forever on a dead IAudioClient.
                if (++timeout_ticks < 8) {
                    continue;
                }
                timeout_ticks = 0;
                UINT32 probe_frames = 0;
                HRESULT probe_hr = capture->GetNextPacketSize(&probe_frames);
                if (FAILED(probe_hr)) {
                    sess->last_hr.store(static_cast<int32_t>(probe_hr), std::memory_order_relaxed);
                    break;
                }
                if (probe_frames == 0) {
                    continue;
                }
            } else if (wr != WAIT_OBJECT_0 + 1) {
                break;
            } else {
                timeout_ticks = 0;
            }

            UINT32 packet_frames = 0;
            while (true) {
                hr = capture->GetNextPacketSize(&packet_frames);
                if (FAILED(hr)) {
                    sess->last_hr.store(static_cast<int32_t>(hr), std::memory_order_relaxed);
                    break;
                }
                if (packet_frames == 0) {
                    break;
                }
                BYTE* data = nullptr;
                UINT32 num_frames = 0;
                DWORD flags = 0;
                hr = capture->GetBuffer(&data, &num_frames, &flags, nullptr, nullptr);
                if (FAILED(hr)) {
                    sess->last_hr.store(static_cast<int32_t>(hr), std::memory_order_relaxed);
                    break;
                }

                int64_t now_qpc = QueryQpc();
                bool is_silent = (flags & AUDCLNT_BUFFERFLAGS_SILENT) != 0 || data == nullptr;
                bool has_signal = false;

                if (!is_silent && num_frames > 0) {
                    size_t total_samples = static_cast<size_t>(num_frames) * kChannels;
                    const float sig_f = (sess->kind == SESSION_MIC_CAPTURE) ? 0.015f : 0.0002f;
                    const int sig_i = (sess->kind == SESSION_MIC_CAPTURE) ? 490 : 6;
                    if (is_float) {
                        const float* fptr = reinterpret_cast<const float*>(data);
                        for (size_t i = 0; i < total_samples; i += 4) {
                            if (std::fabs(fptr[i]) > sig_f) {
                                has_signal = true;
                                break;
                            }
                        }
                        std::lock_guard<std::mutex> lk(sess->buf_mtx);
                        // Only pad a genuine silence gap BEFORE this chunk's start timestamp
                        sess->PadTrueGapLocked(now_qpc, num_frames, 120);
                        sess->WriteFramesFloatLocked(fptr, num_frames);
                        if (now_qpc > sess->last_write_qpc) sess->last_write_qpc = now_qpc;
                    } else {
                        const int16_t* sptr = reinterpret_cast<const int16_t*>(data);
                        for (size_t i = 0; i < total_samples; i += 4) {
                            int v = static_cast<int>(sptr[i]);
                            if (v > sig_i || v < -sig_i) {
                                has_signal = true;
                                break;
                            }
                        }
                        std::lock_guard<std::mutex> lk(sess->buf_mtx);
                        sess->PadTrueGapLocked(now_qpc, num_frames, 120);
                        sess->WriteFramesInt16Locked(sptr, num_frames);
                        if (now_qpc > sess->last_write_qpc) sess->last_write_qpc = now_qpc;
                    }
                } else if (num_frames > 0) {
                    std::lock_guard<std::mutex> lk(sess->buf_mtx);
                    sess->PadTrueGapLocked(now_qpc, num_frames, 120);
                    sess->WriteSilenceLocked(num_frames);
                    if (now_qpc > sess->last_write_qpc) sess->last_write_qpc = now_qpc;
                }

                if (has_signal) {
                    sess->last_signal_qpc.store(now_qpc, std::memory_order_relaxed);
                }

                capture->ReleaseBuffer(num_frames);
            }
            if (FAILED(hr)) {
                break;
            }
        }
        client->Stop();
    }

    sess->running.store(false, std::memory_order_release);
    if (capture) capture->Release();
    if (client) client->Release();
    if (com_inited) CoUninitialize();
    return 0;
}

struct ProbeArg {
    HRESULT hr = E_FAIL;
};

static DWORD WINAPI ProbeThreadProc(LPVOID param) {
    auto* arg = reinterpret_cast<ProbeArg*>(param);
    HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    bool com_inited = SUCCEEDED(hr_com);

    IAudioClient* client = nullptr;
    HRESULT hr = ActivateProcessLoopbackClient(GetCurrentProcessId(), &client);
    if (SUCCEEDED(hr) && client) {
        bool is_float = true;
        hr = InitializeLoopbackClient(client, &is_float);
        client->Release();
    }
    arg->hr = hr;
    if (com_inited) CoUninitialize();
    return 0;
}

// ---------------------------------------------------------------------------
// Pre-Mix Render SFX Shared-Memory Reader (matches ClipMicRenderAPO layout)
// ---------------------------------------------------------------------------
static constexpr uint32_t kRenderRingMagic = 0x434d524e;  // "CMRN"
static constexpr uint32_t kRenderRingVersion = 1;
static constexpr uint32_t kRenderHeaderBytes = 4096;
static constexpr uint32_t kRenderSlotOffset = 256;
static constexpr uint32_t kRenderSlots = 16;
static constexpr uint32_t kRenderSlotFrames = 65536;
static constexpr uint32_t kRenderSlotBytes = kRenderSlotFrames * 2 * sizeof(int16_t);

#pragma pack(push, 1)
struct SharedRenderSlotMeta {
    volatile LONG owner;
    volatile uint32_t mode;
    volatile uint32_t rate;
    volatile uint32_t channels;
    volatile uint32_t endpoint_hash;
    volatile uint32_t generation;
    volatile uint64_t write_pos;
    volatile uint64_t tick;
    volatile int64_t last_write_qpc;
    volatile int64_t last_signal_qpc;
    uint8_t pad[8];
};

struct SharedRenderHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t slot_count;
    uint32_t slot_frames;
    volatile uint32_t effect_version;
    uint32_t pad0;
    volatile uint64_t reader_tick;
    uint8_t pad1[224];
};
#pragma pack(pop)

struct RenderTapSlotBuf {
    std::mutex mtx;
    std::vector<int16_t> ring;  // allocated lazily ONLY when slot is active
    uint32_t capacity_frames = 0;
    uint32_t write_pos = 0;
    uint32_t filled = 0;
    uint32_t generation = 0;
    uint32_t mode = 0;
    uint32_t src_rate = kSampleRate;
    uint64_t shared_read_pos = 0;
    int64_t last_write_qpc = 0;
    int64_t last_signal_qpc = 0;
    uint64_t last_active_tick = 0;
    double resamp_pos = 0.0;
    int16_t prev_sample[2] = {0, 0};
    bool have_prev = false;
    bool active = false;

    void WriteI16Locked(const int16_t* stereo, uint32_t count) {
        if (count == 0 || capacity_frames == 0 || ring.empty()) return;
        if (count >= capacity_frames) {
            const int16_t* tail = stereo + static_cast<size_t>(count - capacity_frames) * kChannels;
            std::memcpy(ring.data(), tail, static_cast<size_t>(capacity_frames) * kChannels * sizeof(int16_t));
            write_pos = 0;
            filled = capacity_frames;
            return;
        }
        uint32_t first = capacity_frames - write_pos;
        if (first > count) first = count;
        std::memcpy(
            ring.data() + static_cast<size_t>(write_pos) * kChannels,
            stereo,
            static_cast<size_t>(first) * kChannels * sizeof(int16_t));
        if (first < count) {
            uint32_t rem = count - first;
            std::memcpy(
                ring.data(),
                stereo + static_cast<size_t>(first) * kChannels,
                static_cast<size_t>(rem) * kChannels * sizeof(int16_t));
        }
        write_pos = (write_pos + count) % capacity_frames;
        filled = (filled + count > capacity_frames) ? capacity_frames : (filled + count);
    }

    void WriteSilenceLocked(uint32_t count) {
        if (count == 0 || capacity_frames == 0 || ring.empty()) return;
        if (count >= capacity_frames) {
            std::memset(ring.data(), 0, static_cast<size_t>(capacity_frames) * kChannels * sizeof(int16_t));
            write_pos = 0;
            filled = capacity_frames;
            return;
        }
        uint32_t first = capacity_frames - write_pos;
        if (first > count) first = count;
        std::memset(
            ring.data() + static_cast<size_t>(write_pos) * kChannels,
            0,
            static_cast<size_t>(first) * kChannels * sizeof(int16_t));
        if (first < count) {
            uint32_t rem = count - first;
            std::memset(ring.data(), 0, static_cast<size_t>(rem) * kChannels * sizeof(int16_t));
        }
        write_pos = (write_pos + count) % capacity_frames;
        filled = (filled + count > capacity_frames) ? capacity_frames : (filled + count);
    }

    void PadTrueGapLocked(int64_t end_qpc, uint32_t out_frames, int64_t threshold_ms) {
        if (ring.empty() || capacity_frames == 0) return;
        int64_t freq = QueryQpcFreq();
        int64_t chunk_qpc = (static_cast<int64_t>(out_frames) * freq) / kSampleRate;
        int64_t chunk_start_qpc = end_qpc - chunk_qpc;
        if (last_write_qpc <= 0) {
            last_write_qpc = chunk_start_qpc;
            return;
        }
        if (chunk_start_qpc <= last_write_qpc) {
            return;
        }
        double gap_s = static_cast<double>(chunk_start_qpc - last_write_qpc) / static_cast<double>(freq);
        if (gap_s * 1000.0 < static_cast<double>(threshold_ms)) return;
        double frames_d = gap_s * static_cast<double>(kSampleRate);
        uint32_t pad = (frames_d >= static_cast<double>(capacity_frames))
            ? capacity_frames
            : static_cast<uint32_t>(frames_d);
        if (pad > 0) {
            WriteSilenceLocked(pad);
            last_write_qpc += (static_cast<int64_t>(pad) * freq) / kSampleRate;
        }
    }

    void PadIdleGapLocked(int64_t now_qpc, int64_t trigger_ms, int64_t cushion_ms) {
        if (last_write_qpc <= 0 || now_qpc <= last_write_qpc || ring.empty() || capacity_frames == 0) return;
        int64_t freq = QueryQpcFreq();
        double dt_ms = (static_cast<double>(now_qpc - last_write_qpc) * 1000.0) / static_cast<double>(freq);
        if (dt_ms < static_cast<double>(trigger_ms)) return;
        double pad_s = (dt_ms - static_cast<double>(cushion_ms)) / 1000.0;
        if (pad_s <= 0.0) return;
        double frames_d = pad_s * static_cast<double>(kSampleRate);
        uint32_t pad = (frames_d >= static_cast<double>(capacity_frames))
            ? capacity_frames
            : static_cast<uint32_t>(frames_d);
        if (pad > 0) {
            WriteSilenceLocked(pad);
            last_write_qpc += (static_cast<int64_t>(pad) * freq) / kSampleRate;
        }
    }
};

struct RenderTapReader {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE map = nullptr;
    void* view = nullptr;
    SharedRenderHeader* hdr = nullptr;
    const int16_t* pcm_base = nullptr;
    HANDLE stop_event = nullptr;
    HANDLE thread = nullptr;
    std::atomic<uint32_t> target_cap_frames{kSampleRate * 10};
    RenderTapSlotBuf slots[kRenderSlots];
};

static bool OpenRenderRingFile(RenderTapReader* r) {
    if (r->hdr) return true;
    wchar_t base[MAX_PATH]{};
    DWORD n = GetEnvironmentVariableW(L"ProgramData", base, MAX_PATH);
    if (!n || n >= MAX_PATH) wcscpy(base, L"C:\\ProgramData");
    wchar_t path[MAX_PATH]{};
    _snwprintf(path, MAX_PATH, L"%ls\\ClipMic\\MicPlugin\\render_ring.bin", base);
    path[MAX_PATH - 1] = 0;

    HANDLE hf = CreateFileW(
        path,
        GENERIC_READ | GENERIC_WRITE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (hf == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER sz{};
    uint64_t need = static_cast<uint64_t>(kRenderHeaderBytes) + static_cast<uint64_t>(kRenderSlots) * kRenderSlotBytes;
    if (!GetFileSizeEx(hf, &sz) || static_cast<uint64_t>(sz.QuadPart) < need) {
        CloseHandle(hf);
        return false;
    }
    HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        return false;
    }
    void* vw = MapViewOfFile(hm, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (!vw) {
        CloseHandle(hm);
        CloseHandle(hf);
        return false;
    }
    auto* h = reinterpret_cast<SharedRenderHeader*>(vw);
    if (h->magic != kRenderRingMagic || h->version != kRenderRingVersion ||
        h->slot_count != kRenderSlots || h->slot_frames != kRenderSlotFrames) {
        UnmapViewOfFile(vw);
        CloseHandle(hm);
        CloseHandle(hf);
        return false;
    }
    r->file = hf;
    r->map = hm;
    r->view = vw;
    r->hdr = h;
    r->pcm_base = reinterpret_cast<const int16_t*>(reinterpret_cast<const BYTE*>(vw) + kRenderHeaderBytes);
    return true;
}

static DWORD WINAPI RenderTapThreadProc(LPVOID param) {
    auto* r = reinterpret_cast<RenderTapReader*>(param);
    std::vector<int16_t> scratch;
    scratch.reserve(4096 * 2);
    std::vector<int16_t> resamp;
    resamp.reserve(4096 * 2);

    while (true) {
        DWORD wr = WaitForSingleObject(r->stop_event, 20);
        if (wr == WAIT_OBJECT_0) break;

        if (!r->hdr) {
            if (!OpenRenderRingFile(r)) {
                if (WaitForSingleObject(r->stop_event, 500) == WAIT_OBJECT_0) break;
                continue;
            }
        }

        uint64_t now = GetTickCount64();
        r->hdr->reader_tick = now;
        int64_t now_qpc = QueryQpc();
        uint32_t want_cap = r->target_cap_frames.load(std::memory_order_relaxed);
        auto* metas = reinterpret_cast<SharedRenderSlotMeta*>(
            reinterpret_cast<BYTE*>(r->hdr) + kRenderSlotOffset);

        for (uint32_t s = 0; s < kRenderSlots; ++s) {
            SharedRenderSlotMeta& sm = metas[s];
            RenderTapSlotBuf& lb = r->slots[s];
            LONG owner = sm.owner;
            uint64_t stick = sm.tick;
            bool live = (owner != 0) && (now >= stick ? (now - stick) < 2500 : true);

            std::lock_guard<std::mutex> lk(lb.mtx);
            if (!live) {
                if (lb.active && now > lb.last_active_tick && (now - lb.last_active_tick) > 15000) {
                    std::vector<int16_t>().swap(lb.ring);
                    lb.capacity_frames = 0;
                    lb.write_pos = 0;
                    lb.filled = 0;
                    lb.active = false;
                } else if (lb.active) {
                    lb.PadIdleGapLocked(now_qpc, 200, 100);
                }
                continue;
            }

            uint32_t gen = sm.generation;
            uint32_t rate = sm.rate;
            if (rate < 8000 || rate > 384000) rate = kSampleRate;

            // Lazy-allocate RAM ONLY once this stream actually emits non-silent audio
            if (sm.last_signal_qpc <= 0 && !lb.active) {
                continue;
            }

            if (!lb.active || lb.generation != gen || lb.ring.empty()) {
                lb.ring.assign(static_cast<size_t>(want_cap) * kChannels, 0);
                lb.capacity_frames = want_cap;
                lb.write_pos = 0;
                lb.filled = 0;
                lb.generation = gen;
                lb.mode = sm.mode;
                lb.src_rate = rate;
                lb.resamp_pos = 0.0;
                lb.prev_sample[0] = 0;
                lb.prev_sample[1] = 0;
                lb.have_prev = false;
                uint64_t wp0 = sm.write_pos;
                MemoryBarrier();
                uint64_t back0 = (wp0 > 4096) ? 4096 : wp0;
                lb.shared_read_pos = wp0 - back0;
                lb.last_write_qpc = 0;
                lb.last_signal_qpc = sm.last_signal_qpc;
                lb.active = true;
            }
            if (lb.src_rate != rate) {
                lb.src_rate = rate;
                lb.resamp_pos = 0.0;
                lb.have_prev = false;
            }
            lb.mode = sm.mode;
            lb.last_active_tick = now;

            uint64_t wp = sm.write_pos;
            MemoryBarrier();
            int64_t sqpc = sm.last_write_qpc;
            if (sqpc <= 0) sqpc = now_qpc;
            int64_t s_sig_qpc = sm.last_signal_qpc;
            if (wp < lb.shared_read_pos || (wp - lb.shared_read_pos) > kRenderSlotFrames) {
                uint64_t back = (wp > 2048) ? 2048 : wp;
                lb.shared_read_pos = wp - back;
                lb.resamp_pos = 0.0;
                lb.have_prev = false;
            }
            uint32_t avail = static_cast<uint32_t>(wp - lb.shared_read_pos);
            if (avail == 0) {
                lb.PadIdleGapLocked(now_qpc, 200, 100);
                continue;
            }

            scratch.resize(static_cast<size_t>(avail) * kChannels);
            const int16_t* sring = r->pcm_base + static_cast<size_t>(s) * (kRenderSlotFrames * kChannels);
            const uint32_t mask = kRenderSlotFrames - 1;
            uint32_t start = static_cast<uint32_t>(lb.shared_read_pos & mask);
            uint32_t first = kRenderSlotFrames - start;
            if (first > avail) first = avail;
            std::memcpy(
                scratch.data(),
                sring + static_cast<size_t>(start) * kChannels,
                static_cast<size_t>(first) * kChannels * sizeof(int16_t));
            if (first < avail) {
                uint32_t rem = avail - first;
                std::memcpy(
                    scratch.data() + static_cast<size_t>(first) * kChannels,
                    sring,
                    static_cast<size_t>(rem) * kChannels * sizeof(int16_t));
            }
            MemoryBarrier();
            uint64_t wp_after = sm.write_pos;
            if (wp_after < lb.shared_read_pos || (wp_after - lb.shared_read_pos) > kRenderSlotFrames) {
                // Writer lapped the ring mid-copy (heavy OS stall): discard torn copy and resync cleanly
                lb.shared_read_pos = wp_after;
                lb.resamp_pos = 0.0;
                lb.have_prev = false;
                continue;
            }
            lb.shared_read_pos = wp;

            if (s_sig_qpc > lb.last_signal_qpc) {
                lb.last_signal_qpc = s_sig_qpc;
            }

            if (rate == kSampleRate) {
                lb.PadTrueGapLocked(sqpc, avail, 120);
                lb.WriteI16Locked(scratch.data(), avail);
                if (sqpc > lb.last_write_qpc) lb.last_write_qpc = sqpc;
            } else {
                // Continuous-phase linear resampler (zero block-boundary clicks on 16/24/44.1 kHz streams)
                if (!lb.have_prev) {
                    lb.prev_sample[0] = scratch[0];
                    lb.prev_sample[1] = scratch[1];
                    lb.resamp_pos = 0.0;
                    lb.have_prev = true;
                }
                double step = static_cast<double>(rate) / static_cast<double>(kSampleRate);
                double limit = static_cast<double>(avail) - 1.0;
                resamp.clear();
                while (lb.resamp_pos < limit) {
                    int32_t i0 = static_cast<int32_t>(std::floor(lb.resamp_pos));
                    int32_t i1 = i0 + 1;
                    if (i1 >= static_cast<int32_t>(avail)) i1 = static_cast<int32_t>(avail) - 1;
                    float frac = static_cast<float>(lb.resamp_pos - static_cast<double>(i0));
                    for (uint32_t c = 0; c < kChannels; ++c) {
                        float a = (i0 < 0)
                            ? static_cast<float>(lb.prev_sample[c])
                            : static_cast<float>(scratch[static_cast<size_t>(i0) * kChannels + c]);
                        float b = (i1 < 0)
                            ? static_cast<float>(lb.prev_sample[c])
                            : static_cast<float>(scratch[static_cast<size_t>(i1) * kChannels + c]);
                        resamp.push_back(static_cast<int16_t>(std::lrintf(a + (b - a) * frac)));
                    }
                    lb.resamp_pos += step;
                }
                lb.prev_sample[0] = scratch[static_cast<size_t>(avail - 1) * kChannels];
                lb.prev_sample[1] = scratch[static_cast<size_t>(avail - 1) * kChannels + 1];
                lb.resamp_pos -= static_cast<double>(avail);

                uint32_t out_n = static_cast<uint32_t>(resamp.size() / kChannels);
                if (out_n > 0) {
                    lb.PadTrueGapLocked(sqpc, out_n, 120);
                    lb.WriteI16Locked(resamp.data(), out_n);
                    if (sqpc > lb.last_write_qpc) lb.last_write_qpc = sqpc;
                }
            }
        }
    }
    return 0;
}

static void* StartSession(ProcLoopSession* sess, double duration_s, int32_t* out_hr) {
    uint32_t cap = ClampCapacityFrames(duration_s);
    sess->capacity_frames = cap;
    sess->ring.assign(static_cast<size_t>(cap) * kChannels, 0);

    sess->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    sess->ready_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    sess->init_done_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!sess->stop_event || !sess->ready_event || !sess->init_done_event) {
        HRESULT hr = HRESULT_FROM_WIN32(GetLastError());
        if (out_hr) *out_hr = static_cast<int32_t>(hr);
        if (sess->stop_event) CloseHandle(sess->stop_event);
        if (sess->ready_event) CloseHandle(sess->ready_event);
        if (sess->init_done_event) CloseHandle(sess->init_done_event);
        delete sess;
        return nullptr;
    }

    sess->thread = CreateThread(nullptr, 0, CaptureThreadProc, sess, 0, nullptr);
    if (!sess->thread) {
        HRESULT hr = HRESULT_FROM_WIN32(GetLastError());
        if (out_hr) *out_hr = static_cast<int32_t>(hr);
        CloseHandle(sess->stop_event);
        CloseHandle(sess->ready_event);
        CloseHandle(sess->init_done_event);
        delete sess;
        return nullptr;
    }

    DWORD wr = WaitForSingleObject(sess->init_done_event, 4000);
    if (wr != WAIT_OBJECT_0 || FAILED(sess->init_hr)) {
        HRESULT hr = (wr != WAIT_OBJECT_0) ? HRESULT_FROM_WIN32(ERROR_TIMEOUT) : sess->init_hr;
        if (out_hr) *out_hr = static_cast<int32_t>(hr);
        SetEvent(sess->stop_event);
        WaitForSingleObject(sess->thread, 1500);
        CloseHandle(sess->thread);
        CloseHandle(sess->stop_event);
        CloseHandle(sess->ready_event);
        CloseHandle(sess->init_done_event);
        delete sess;
        return nullptr;
    }

    if (out_hr) *out_hr = S_OK;
    return sess;
}

}  // namespace

extern "C" {

__declspec(dllexport) int procloop_is_supported(int32_t* out_hr) {
    ProbeArg arg{};
    HANDLE th = CreateThread(nullptr, 0, ProbeThreadProc, &arg, 0, nullptr);
    if (!th) {
        if (out_hr) *out_hr = HRESULT_FROM_WIN32(GetLastError());
        return 0;
    }
    DWORD wr = WaitForSingleObject(th, 4000);
    CloseHandle(th);
    if (wr != WAIT_OBJECT_0) {
        if (out_hr) *out_hr = HRESULT_FROM_WIN32(ERROR_TIMEOUT);
        return 0;
    }
    if (out_hr) *out_hr = static_cast<int32_t>(arg.hr);
    return SUCCEEDED(arg.hr) ? 1 : 0;
}

__declspec(dllexport) void* procloop_create(uint32_t target_pid, double duration_s, int32_t* out_hr) {
    if (target_pid == 0 || duration_s <= 0.0) {
        if (out_hr) *out_hr = E_INVALIDARG;
        return nullptr;
    }
    auto* sess = new ProcLoopSession();
    sess->kind = SESSION_PROCLOOP;
    sess->pid = static_cast<DWORD>(target_pid);
    return StartSession(sess, duration_s, out_hr);
}

__declspec(dllexport) void* procloop_create_device(
    const wchar_t* endpoint_id,
    uint32_t role,
    double duration_s,
    int32_t* out_hr) {
    if (duration_s <= 0.0) {
        if (out_hr) *out_hr = E_INVALIDARG;
        return nullptr;
    }
    auto* sess = new ProcLoopSession();
    sess->kind = SESSION_DEVICE_LOOPBACK;
    sess->role = role;
    if (endpoint_id && endpoint_id[0]) {
        sess->endpoint_id = endpoint_id;
    }
    return StartSession(sess, duration_s, out_hr);
}

__declspec(dllexport) void* procloop_create_mic(
    const wchar_t* endpoint_id,
    double duration_s,
    int32_t* out_hr) {
    if (duration_s <= 0.0) {
        if (out_hr) *out_hr = E_INVALIDARG;
        return nullptr;
    }
    auto* sess = new ProcLoopSession();
    sess->kind = SESSION_MIC_CAPTURE;
    sess->role = 0;
    if (endpoint_id && endpoint_id[0]) {
        sess->endpoint_id = endpoint_id;
    }
    return StartSession(sess, duration_s, out_hr);
}

__declspec(dllexport) uint32_t procloop_snapshot(
    void* handle,
    float* out_buf,
    uint32_t max_frames,
    uint32_t* out_sample_rate,
    int64_t* out_end_qpc,
    int64_t* out_qpc_freq) {
    if (!handle) return 0;
    auto* sess = reinterpret_cast<ProcLoopSession*>(handle);

    std::lock_guard<std::mutex> lk(sess->buf_mtx);
    // Read-only snapshot: NEVER mutate the live ring buffer with tail silence here
    // (Python _align_raw_tracks aligns all tracks cleanly using out_end_qpc).
    if (out_sample_rate) *out_sample_rate = kSampleRate;
    if (out_end_qpc) *out_end_qpc = sess->last_write_qpc;
    if (out_qpc_freq) *out_qpc_freq = QueryQpcFreq();

    uint32_t avail = sess->filled;
    if (!out_buf || max_frames == 0 || avail == 0) {
        return avail;
    }

    uint32_t take = (avail > max_frames) ? max_frames : avail;
    uint32_t cap = sess->capacity_frames;
    uint32_t start = (sess->write_pos + cap - take) % cap;

    uint32_t first = cap - start;
    if (first > take) first = take;
    constexpr float kInv32768 = 1.0f / 32768.0f;
    const int16_t* src1 = sess->ring.data() + static_cast<size_t>(start) * kChannels;
    size_t first_samples = static_cast<size_t>(first) * kChannels;
    for (size_t i = 0; i < first_samples; ++i) {
        out_buf[i] = static_cast<float>(src1[i]) * kInv32768;
    }
    if (first < take) {
        uint32_t rem = take - first;
        const int16_t* src2 = sess->ring.data();
        float* dst2 = out_buf + first_samples;
        size_t rem_samples = static_cast<size_t>(rem) * kChannels;
        for (size_t i = 0; i < rem_samples; ++i) {
            dst2[i] = static_cast<float>(src2[i]) * kInv32768;
        }
    }
    return take;
}

__declspec(dllexport) int64_t procloop_ms_since_signal(void* handle) {
    if (!handle) return -1;
    auto* sess = reinterpret_cast<ProcLoopSession*>(handle);
    int64_t sig = sess->last_signal_qpc.load(std::memory_order_relaxed);
    if (sig <= 0) return -1;
    int64_t now = QueryQpc();
    if (now <= sig) return 0;
    return ((now - sig) * 1000LL) / QueryQpcFreq();
}

__declspec(dllexport) int procloop_is_running(void* handle) {
    if (!handle) return 0;
    auto* sess = reinterpret_cast<ProcLoopSession*>(handle);
    return sess->running.load(std::memory_order_acquire) ? 1 : 0;
}

__declspec(dllexport) int32_t procloop_last_error(void* handle) {
    if (!handle) return E_INVALIDARG;
    auto* sess = reinterpret_cast<ProcLoopSession*>(handle);
    return sess->last_hr.load(std::memory_order_relaxed);
}

__declspec(dllexport) uint32_t procloop_capacity_frames(void* handle) {
    if (!handle) return 0;
    auto* sess = reinterpret_cast<ProcLoopSession*>(handle);
    std::lock_guard<std::mutex> lk(sess->buf_mtx);
    return sess->capacity_frames;
}

__declspec(dllexport) int procloop_resize(void* handle, double duration_s) {
    if (!handle || duration_s <= 0.0) return 0;
    auto* sess = reinterpret_cast<ProcLoopSession*>(handle);
    uint32_t new_cap = ClampCapacityFrames(duration_s);

    std::lock_guard<std::mutex> lk(sess->buf_mtx);
    if (new_cap == sess->capacity_frames) {
        return 1;
    }
    uint32_t keep = (sess->filled > new_cap) ? new_cap : sess->filled;
    std::vector<int16_t> new_ring(static_cast<size_t>(new_cap) * kChannels, 0);
    if (keep > 0 && sess->capacity_frames > 0) {
        uint32_t old_cap = sess->capacity_frames;
        uint32_t start = (sess->write_pos + old_cap - keep) % old_cap;
        uint32_t first = old_cap - start;
        if (first > keep) first = keep;
        std::memcpy(
            new_ring.data(),
            sess->ring.data() + static_cast<size_t>(start) * kChannels,
            static_cast<size_t>(first) * kChannels * sizeof(int16_t));
        if (first < keep) {
            uint32_t rem = keep - first;
            std::memcpy(
                new_ring.data() + static_cast<size_t>(first) * kChannels,
                sess->ring.data(),
                static_cast<size_t>(rem) * kChannels * sizeof(int16_t));
        }
    }
    sess->ring.swap(new_ring);
    sess->capacity_frames = new_cap;
    sess->filled = keep;
    sess->write_pos = (keep < new_cap) ? keep : 0;
    return 1;
}

__declspec(dllexport) void procloop_destroy(void* handle) {
    if (!handle) return;
    auto* sess = reinterpret_cast<ProcLoopSession*>(handle);
    if (sess->stop_event) {
        SetEvent(sess->stop_event);
    }
    if (sess->thread) {
        WaitForSingleObject(sess->thread, 2500);
        CloseHandle(sess->thread);
    }
    if (sess->stop_event) CloseHandle(sess->stop_event);
    if (sess->ready_event) CloseHandle(sess->ready_event);
    if (sess->init_done_event) CloseHandle(sess->init_done_event);
    delete sess;
}

__declspec(dllexport) void* rendertap_create(double duration_s) {
    if (duration_s <= 0.0) return nullptr;
    auto* r = new RenderTapReader();
    r->target_cap_frames.store(ClampCapacityFrames(duration_s), std::memory_order_relaxed);
    r->stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    if (!r->stop_event) {
        delete r;
        return nullptr;
    }
    r->thread = CreateThread(nullptr, 0, RenderTapThreadProc, r, 0, nullptr);
    if (!r->thread) {
        CloseHandle(r->stop_event);
        delete r;
        return nullptr;
    }
    return r;
}

__declspec(dllexport) int rendertap_resize(void* handle, double duration_s) {
    if (!handle || duration_s <= 0.0) return 0;
    auto* r = reinterpret_cast<RenderTapReader*>(handle);
    uint32_t new_cap = ClampCapacityFrames(duration_s);
    r->target_cap_frames.store(new_cap, std::memory_order_relaxed);
    for (uint32_t s = 0; s < kRenderSlots; ++s) {
        RenderTapSlotBuf& lb = r->slots[s];
        std::lock_guard<std::mutex> lk(lb.mtx);
        if (lb.ring.empty() || lb.capacity_frames == new_cap) continue;
        uint32_t keep = (lb.filled > new_cap) ? new_cap : lb.filled;
        std::vector<int16_t> nr(static_cast<size_t>(new_cap) * kChannels, 0);
        if (keep > 0 && lb.capacity_frames > 0) {
            uint32_t old_cap = lb.capacity_frames;
            uint32_t start = (lb.write_pos + old_cap - keep) % old_cap;
            uint32_t first = old_cap - start;
            if (first > keep) first = keep;
            std::memcpy(
                nr.data(),
                lb.ring.data() + static_cast<size_t>(start) * kChannels,
                static_cast<size_t>(first) * kChannels * sizeof(int16_t));
            if (first < keep) {
                uint32_t rem = keep - first;
                std::memcpy(
                    nr.data() + static_cast<size_t>(first) * kChannels,
                    lb.ring.data(),
                    static_cast<size_t>(rem) * kChannels * sizeof(int16_t));
            }
        }
        lb.ring.swap(nr);
        lb.capacity_frames = new_cap;
        lb.filled = keep;
        lb.write_pos = (keep < new_cap) ? keep : 0;
    }
    return 1;
}

__declspec(dllexport) uint32_t rendertap_active_mask(void* handle) {
    if (!handle) return 0;
    auto* r = reinterpret_cast<RenderTapReader*>(handle);
    uint32_t mask = 0;
    for (uint32_t s = 0; s < kRenderSlots; ++s) {
        std::lock_guard<std::mutex> lk(r->slots[s].mtx);
        if (r->slots[s].active && r->slots[s].filled > 0) {
            mask |= (1u << s);
        }
    }
    return mask;
}

__declspec(dllexport) uint32_t rendertap_snapshot_slot(
    void* handle,
    uint32_t slot_idx,
    float* out_buf,
    uint32_t max_frames,
    uint32_t* out_mode,
    uint32_t* out_sample_rate,
    int64_t* out_end_qpc,
    int64_t* out_qpc_freq,
    int64_t* out_ms_since_signal) {
    if (!handle || slot_idx >= kRenderSlots) return 0;
    auto* r = reinterpret_cast<RenderTapReader*>(handle);
    RenderTapSlotBuf& lb = r->slots[slot_idx];
    std::lock_guard<std::mutex> lk(lb.mtx);
    if (!lb.active || lb.ring.empty() || lb.filled == 0) return 0;

    int64_t now_qpc = QueryQpc();
    // Read-only snapshot: NEVER mutate lb.ring with tail silence while live audio is in flight
    // (Python _align_raw_tracks aligns all slots cleanly using out_end_qpc).

    if (out_mode) *out_mode = lb.mode;
    if (out_sample_rate) *out_sample_rate = kSampleRate;
    if (out_end_qpc) *out_end_qpc = lb.last_write_qpc;
    if (out_qpc_freq) *out_qpc_freq = QueryQpcFreq();
    if (out_ms_since_signal) {
        if (lb.last_signal_qpc <= 0) *out_ms_since_signal = -1;
        else if (now_qpc <= lb.last_signal_qpc) *out_ms_since_signal = 0;
        else *out_ms_since_signal = ((now_qpc - lb.last_signal_qpc) * 1000LL) / QueryQpcFreq();
    }

    uint32_t avail = lb.filled;
    if (!out_buf || max_frames == 0) return avail;
    uint32_t take = (avail > max_frames) ? max_frames : avail;
    uint32_t cap = lb.capacity_frames;
    uint32_t start = (lb.write_pos + cap - take) % cap;
    uint32_t first = cap - start;
    if (first > take) first = take;
    constexpr float kInv32768 = 1.0f / 32768.0f;
    const int16_t* src1 = lb.ring.data() + static_cast<size_t>(start) * kChannels;
    size_t first_samples = static_cast<size_t>(first) * kChannels;
    for (size_t i = 0; i < first_samples; ++i) {
        out_buf[i] = static_cast<float>(src1[i]) * kInv32768;
    }
    if (first < take) {
        uint32_t rem = take - first;
        const int16_t* src2 = lb.ring.data();
        float* dst2 = out_buf + first_samples;
        size_t rem_samples = static_cast<size_t>(rem) * kChannels;
        for (size_t i = 0; i < rem_samples; ++i) {
            dst2[i] = static_cast<float>(src2[i]) * kInv32768;
        }
    }
    return take;
}

__declspec(dllexport) void rendertap_destroy(void* handle) {
    if (!handle) return;
    auto* r = reinterpret_cast<RenderTapReader*>(handle);
    if (r->stop_event) SetEvent(r->stop_event);
    if (r->thread) {
        WaitForSingleObject(r->thread, 2500);
        CloseHandle(r->thread);
    }
    if (r->stop_event) CloseHandle(r->stop_event);
    if (r->view) UnmapViewOfFile(r->view);
    if (r->map) CloseHandle(r->map);
    if (r->file != INVALID_HANDLE_VALUE) CloseHandle(r->file);
    delete r;
}

}  // extern "C"
