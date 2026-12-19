using System.Runtime.InteropServices;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace PresenterOverlay.Audio;

public enum MicStatus
{
    Off,
    Listening,
    PermissionDenied,
    DeviceUnavailable,
    DeviceDisconnected,
}

public sealed record MicFaultInfo(MicStatus Status, string Message, string RecoveryHint);

/// <summary>
/// Strictly opt-in local microphone PCM capture via NAudio WASAPI.
/// Default OFF; never opens the microphone automatically, never writes recordings to disk,
/// never plays back audio, and closes the avatar's mouth immediately on permission denial or disconnect.
/// </summary>
public sealed class MicCaptureService : IDisposable
{
    private WasapiCapture? _capture;
    private readonly object _sync = new();
    private bool _userRequestedStop;

    public MicStatus Status { get; private set; } = MicStatus.Off;

    /// <summary>Raised with mono 16-bit PCM bytes and sample rate whenever audio arrives.</summary>
    public event Action<byte[], int>? PcmChunkAvailable;

    /// <summary>Raised when permission is denied, no device exists, or the active mic disconnects.</summary>
    public event Action<MicFaultInfo>? FaultOccurred;

    /// <summary>Raised when status changes cleanly.</summary>
    public event Action<MicStatus>? StatusChanged;

    public static MicFaultInfo ClassifyException(Exception ex)
    {
        if (ex is UnauthorizedAccessException ||
            (ex is COMException com && unchecked((uint)com.HResult) == 0x80070005u))
        {
            return new MicFaultInfo(
                MicStatus.PermissionDenied,
                "Microphone access was denied by Windows privacy settings.",
                "Open Windows Settings -> Privacy & security -> Microphone, allow desktop apps, then click Enable Microphone again."
            );
        }
        if (ex is COMException com2 &&
            (unchecked((uint)com2.HResult) == 0x88890004u || unchecked((uint)com2.HResult) == 0x80070490u))
        {
            return new MicFaultInfo(
                MicStatus.DeviceUnavailable,
                "No active microphone device was found or the device was invalidated.",
                "Connect or enable a default input microphone in Windows Sound settings, then click Enable Microphone."
            );
        }
        return new MicFaultInfo(
            MicStatus.DeviceDisconnected,
            $"Microphone capture stopped unexpectedly: {ex.Message}",
            "Check your microphone connection and click Enable Microphone to reconnect."
        );
    }

    public bool TryStart()
    {
        lock (_sync)
        {
            if (Status == MicStatus.Listening) return true;
            _userRequestedStop = false;
            try
            {
                using var enumerator = new MMDeviceEnumerator();
                var device = enumerator.GetDefaultAudioEndpoint(DataFlow.Capture, Role.Communications);
                var capture = new WasapiCapture(device, useEventSync: true, audioBufferMillisecondsLength: 20);
                capture.DataAvailable += OnDataAvailable;
                capture.RecordingStopped += OnRecordingStopped;
                capture.StartRecording();
                _capture = capture;
                Status = MicStatus.Listening;
                StatusChanged?.Invoke(Status);
                return true;
            }
            catch (Exception ex)
            {
                var fault = ClassifyException(ex);
                Status = fault.Status;
                StatusChanged?.Invoke(Status);
                FaultOccurred?.Invoke(fault);
                return false;
            }
        }
    }

    public void Stop()
    {
        lock (_sync)
        {
            _userRequestedStop = true;
            CleanupLocked();
            Status = MicStatus.Off;
            StatusChanged?.Invoke(Status);
        }
    }

    private void CleanupLocked()
    {
        if (_capture is null) return;
        try
        {
            _capture.DataAvailable -= OnDataAvailable;
            _capture.RecordingStopped -= OnRecordingStopped;
            _capture.StopRecording();
        }
        catch
        {
            // Ignore cleanup errors on disconnected devices
        }
        finally
        {
            _capture.Dispose();
            _capture = null;
        }
    }

    private void OnDataAvailable(object? sender, WaveInEventArgs e)
    {
        if (e.BytesRecorded <= 0 || _capture is null) return;
        var fmt = _capture.WaveFormat;
        byte[] mono16 = ConvertToMonoInt16(e.Buffer, e.BytesRecorded, fmt);
        if (mono16.Length > 0)
        {
            PcmChunkAvailable?.Invoke(mono16, fmt.SampleRate);
        }
    }

    private void OnRecordingStopped(object? sender, StoppedEventArgs e)
    {
        MicFaultInfo? fault = null;
        lock (_sync)
        {
            bool unexpected = !_userRequestedStop || e.Exception is not null;
            CleanupLocked();
            if (unexpected)
            {
                fault = e.Exception is not null
                    ? ClassifyException(e.Exception)
                    : new MicFaultInfo(
                        MicStatus.DeviceDisconnected,
                        "Microphone disconnected while streaming.",
                        "Reconnect the microphone and click Enable Microphone to resume."
                    );
                Status = fault.Status;
            }
            else
            {
                Status = MicStatus.Off;
            }
        }
        StatusChanged?.Invoke(Status);
        if (fault is not null)
        {
            FaultOccurred?.Invoke(fault);
        }
    }

    /// <summary>Convert IEEE float or 16-bit multi-channel WASAPI buffer into mono int16le PCM bytes.</summary>
    public static byte[] ConvertToMonoInt16(byte[] buffer, int bytesRecorded, WaveFormat fmt)
    {
        int ch = Math.Max(1, fmt.Channels);
        if (fmt.Encoding == WaveFormatEncoding.IeeeFloat && fmt.BitsPerSample == 32)
        {
            int frames = bytesRecorded / (4 * ch);
            var outBytes = new byte[frames * 2];
            for (int i = 0; i < frames; i++)
            {
                float sum = 0f;
                for (int c = 0; c < ch; c++)
                {
                    sum += BitConverter.ToSingle(buffer, (i * ch + c) * 4);
                }
                float avg = Math.Clamp(sum / ch, -1f, 1f);
                short s = (short)Math.Round(avg * 32767f);
                outBytes[i * 2] = (byte)(s & 0xFF);
                outBytes[i * 2 + 1] = (byte)((s >> 8) & 0xFF);
            }
            return outBytes;
        }
        if (fmt.BitsPerSample == 16)
        {
            int frames = bytesRecorded / (2 * ch);
            var outBytes = new byte[frames * 2];
            for (int i = 0; i < frames; i++)
            {
                int sum = 0;
                for (int c = 0; c < ch; c++)
                {
                    sum += BitConverter.ToInt16(buffer, (i * ch + c) * 2);
                }
                short s = (short)Math.Clamp(sum / ch, short.MinValue, short.MaxValue);
                outBytes[i * 2] = (byte)(s & 0xFF);
                outBytes[i * 2 + 1] = (byte)((s >> 8) & 0xFF);
            }
            return outBytes;
        }
        return Array.Empty<byte>();
    }

    public void Dispose() => Stop();
}
