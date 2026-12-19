using System.Diagnostics;
using System.IO;
using System.Text;
using System.Text.Json;
using NAudio.Wave;

namespace PresenterOverlay.Bridge;

/// <summary>
/// Stateless stdio NDJSON bridge to ``presenter3d stream-pipe``.
/// Consumes only the public Presenter3D CLI contract — zero background HTTP/WebSocket server.
/// </summary>
public sealed class PresenterBridge : IDisposable
{
    private Process? _proc;
    private CancellationTokenSource? _readCts;
    private readonly SemaphoreSlim _writeLock = new(1, 1);

    public bool IsRunning => _proc is { HasExited: false };

    public event Action<JsonElement>? PoseFrameReceived;
    public event Action<string>? BridgeError;

    public static string BuildPcmCommandJson(byte[] pcmInt16Bytes, int sampleRate)
    {
        return JsonSerializer.Serialize(new
        {
            cmd = "pcm",
            pcm_b64 = Convert.ToBase64String(pcmInt16Bytes),
            sample_rate = sampleRate,
        });
    }

    public static string BuildCueCommandJson(object cue)
    {
        return JsonSerializer.Serialize(new { cmd = "cue", cue });
    }

    public async Task StartAsync(string presenterCliExe, string? rigPath, int sampleRate = 16000, string camera = "half")
    {
        Stop();
        var args = new StringBuilder($"stream-pipe --sample-rate {sampleRate} --camera \"{camera}\"");
        if (!string.IsNullOrWhiteSpace(rigPath))
        {
            args.Append($" --rig \"{rigPath}\"");
        }

        var psi = new ProcessStartInfo
        {
            FileName = presenterCliExe,
            Arguments = args.ToString(),
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
        };

        var proc = Process.Start(psi) ?? throw new InvalidOperationException("Failed to launch presenter3d stream-pipe.");
        _proc = proc;
        _readCts = new CancellationTokenSource();

        // Wait for initial {"event":"ready"} handshake
        string? readyLine = await proc.StandardOutput.ReadLineAsync(_readCts.Token);
        if (string.IsNullOrWhiteSpace(readyLine))
        {
            string err = await proc.StandardError.ReadToEndAsync();
            Stop();
            throw new InvalidOperationException($"presenter3d stream-pipe exited before ready: {err}");
        }

        _ = Task.Run(() => ReadLoopAsync(proc, _readCts.Token));
    }

    private async Task ReadLoopAsync(Process proc, CancellationToken ct)
    {
        try
        {
            while (!ct.IsCancellationRequested && !proc.HasExited)
            {
                string? line = await proc.StandardOutput.ReadLineAsync(ct);
                if (line is null) break;
                if (string.IsNullOrWhiteSpace(line)) continue;
                using var doc = JsonDocument.Parse(line);
                var root = doc.RootElement;
                if (root.TryGetProperty("event", out var evProp))
                {
                    string? ev = evProp.GetString();
                    if (ev == "pose" && root.TryGetProperty("frame", out var frameEl))
                    {
                        PoseFrameReceived?.Invoke(frameEl.Clone());
                    }
                    else if (ev == "error" && root.TryGetProperty("message", out var msgEl))
                    {
                        BridgeError?.Invoke(msgEl.GetString() ?? "Unknown stream-pipe error");
                    }
                }
            }
        }
        catch (OperationCanceledException) { }
        catch (Exception ex)
        {
            BridgeError?.Invoke(ex.Message);
        }
    }

    private async Task SendLineAsync(string jsonLine)
    {
        if (!IsRunning || _proc is null) return;
        await _writeLock.WaitAsync();
        try
        {
            await _proc.StandardInput.WriteLineAsync(jsonLine);
            await _proc.StandardInput.FlushAsync();
        }
        finally
        {
            _writeLock.Release();
        }
    }

    public Task SendPcmAsync(byte[] pcmInt16Bytes, int sampleRate) =>
        SendLineAsync(BuildPcmCommandJson(pcmInt16Bytes, sampleRate));

    public Task SendCueAsync(object cue) =>
        SendLineAsync(BuildCueCommandJson(cue));

    public Task FlushAsync() => SendLineAsync("{\"cmd\":\"flush\"}");
    public Task ResetAsync() => SendLineAsync("{\"cmd\":\"reset\"}");

    /// <summary>
    /// Replay a local WAV file in real-time 20 ms chunks through the live streaming pipeline
    /// so real-time lip-sync &amp; gestures can be verified without opening any microphone.
    /// </summary>
    public async Task StreamWavRealtimeAsync(string wavPath, int chunkMs = 20, CancellationToken ct = default)
    {
        await ResetAsync();
        using var reader = new AudioFileReader(wavPath);
        int sr = reader.WaveFormat.SampleRate;
        int ch = reader.WaveFormat.Channels;
        int framesPerChunk = Math.Max(1, (int)Math.Round(sr * chunkMs / 1000.0));
        var floatBuf = new float[framesPerChunk * ch];
        var sw = Stopwatch.StartNew();
        long sentFrames = 0;

        while (!ct.IsCancellationRequested)
        {
            int read = reader.Read(floatBuf, 0, floatBuf.Length);
            if (read <= 0) break;
            int framesRead = read / ch;
            var pcm16 = new byte[framesRead * 2];
            for (int i = 0; i < framesRead; i++)
            {
                float sum = 0f;
                for (int c = 0; c < ch; c++) sum += floatBuf[i * ch + c];
                short s = (short)Math.Round(Math.Clamp(sum / ch, -1f, 1f) * 32767f);
                pcm16[i * 2] = (byte)(s & 0xFF);
                pcm16[i * 2 + 1] = (byte)((s >> 8) & 0xFF);
            }
            await SendPcmAsync(pcm16, sr);
            sentFrames += framesRead;
            double targetMs = (sentFrames * 1000.0) / sr;
            double waitMs = targetMs - sw.Elapsed.TotalMilliseconds;
            if (waitMs > 1.0)
            {
                await Task.Delay(TimeSpan.FromMilliseconds(waitMs), ct);
            }
        }
        await FlushAsync();
    }

    public void Stop()
    {
        _readCts?.Cancel();
        if (_proc is not null)
        {
            try
            {
                if (!_proc.HasExited)
                {
                    _proc.StandardInput.WriteLine("{\"cmd\":\"quit\"}");
                    _proc.StandardInput.Flush();
                    if (!_proc.WaitForExit(400)) _proc.Kill(entireProcessTree: true);
                }
            }
            catch { }
            finally
            {
                _proc.Dispose();
                _proc = null;
            }
        }
        _readCts?.Dispose();
        _readCts = null;
    }

    public void Dispose()
    {
        Stop();
        _writeLock.Dispose();
    }
}
