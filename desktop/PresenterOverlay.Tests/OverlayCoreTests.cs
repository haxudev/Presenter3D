using System.Runtime.InteropServices;
using System.Text.Json;
using NAudio.Wave;
using PresenterOverlay;
using PresenterOverlay.Audio;
using PresenterOverlay.Bridge;
using Xunit;

namespace PresenterOverlay.Tests;

public class OverlayCoreTests
{
    [Fact]
    public void ComputeOverlayExStyle_SetsNoActivateToolWindowAndClickThrough()
    {
        int clickThroughOn = Win32OverlayHelper.ComputeOverlayExStyle(0, clickThrough: true, noActivate: true);
        Assert.True((clickThroughOn & Win32OverlayHelper.WS_EX_NOACTIVATE) != 0);
        Assert.True((clickThroughOn & Win32OverlayHelper.WS_EX_TOOLWINDOW) != 0);
        Assert.True((clickThroughOn & Win32OverlayHelper.WS_EX_TRANSPARENT) != 0);

        int clickThroughOff = Win32OverlayHelper.ComputeOverlayExStyle(clickThroughOn, clickThrough: false, noActivate: true);
        Assert.True((clickThroughOff & Win32OverlayHelper.WS_EX_NOACTIVATE) != 0);
        Assert.True((clickThroughOff & Win32OverlayHelper.WS_EX_TRANSPARENT) == 0);
    }

    [Fact]
    public void ComputeCornerPosition_HandlesMultiMonitorAndDpiScaling()
    {
        var secondary = new MonitorBounds("Display 2", Left: 1920, Top: 0, Width: 2560, Height: 1440, IsPrimary: false);
        var (brLeft, brTop) = Win32OverlayHelper.ComputeCornerPosition(secondary, windowSizeDip: 360, OverlayCorner.BottomRight, dpiScale: 1.25, marginDip: 20);
        Assert.Equal(1920 / 1.25 + (2560 / 1.25 - 360 - 20), brLeft, precision: 2);
        Assert.Equal(1440 / 1.25 - 360 - 20, brTop, precision: 2);

        var (tlLeft, tlTop) = Win32OverlayHelper.ComputeCornerPosition(secondary, windowSizeDip: 360, OverlayCorner.TopLeft, dpiScale: 1.0, marginDip: 20);
        Assert.Equal(1940.0, tlLeft, precision: 2);
        Assert.Equal(20.0, tlTop, precision: 2);
    }

    [Fact]
    public void MicCaptureService_DefaultsOffAndClassifiesPermissionAndDisconnectFaults()
    {
        using var mic = new MicCaptureService();
        Assert.Equal(MicStatus.Off, mic.Status);

        var denied = MicCaptureService.ClassifyException(new UnauthorizedAccessException("Access denied"));
        Assert.Equal(MicStatus.PermissionDenied, denied.Status);
        Assert.Contains("Privacy", denied.RecoveryHint, StringComparison.OrdinalIgnoreCase);

        var missing = MicCaptureService.ClassifyException(new COMException("No endpoint", unchecked((int)0x80070490u)));
        Assert.Equal(MicStatus.DeviceUnavailable, missing.Status);

        var generic = MicCaptureService.ClassifyException(new InvalidOperationException("USB unplugged"));
        Assert.Equal(MicStatus.DeviceDisconnected, generic.Status);
    }

    [Fact]
    public void ConvertToMonoInt16_MixesStereoFloatCleanly()
    {
        var fmt = WaveFormat.CreateIeeeFloatWaveFormat(16000, 2);
        var buf = new byte[4 * 2 * 2]; // 2 stereo float frames
        BitConverter.GetBytes(0.5f).CopyTo(buf, 0);
        BitConverter.GetBytes(-0.5f).CopyTo(buf, 4); // avg = 0.0
        BitConverter.GetBytes(1.0f).CopyTo(buf, 8);
        BitConverter.GetBytes(1.0f).CopyTo(buf, 12); // avg = 1.0

        byte[] mono = MicCaptureService.ConvertToMonoInt16(buf, buf.Length, fmt);
        Assert.Equal(4, mono.Length);
        Assert.Equal((short)0, BitConverter.ToInt16(mono, 0));
        Assert.Equal((short)32767, BitConverter.ToInt16(mono, 2));
    }

    [Fact]
    public void PresenterBridge_BuildsValidNdjsonCommands()
    {
        string pcmJson = PresenterBridge.BuildPcmCommandJson(new byte[] { 0, 0, 1, 0 }, 16000);
        using var doc1 = JsonDocument.Parse(pcmJson);
        Assert.Equal("pcm", doc1.RootElement.GetProperty("cmd").GetString());
        Assert.Equal(16000, doc1.RootElement.GetProperty("sample_rate").GetInt32());

        string cueJson = PresenterBridge.BuildCueCommandJson(new { kind = "pose", target = "openPalm.R" });
        using var doc2 = JsonDocument.Parse(cueJson);
        Assert.Equal("cue", doc2.RootElement.GetProperty("cmd").GetString());
        Assert.Equal("openPalm.R", doc2.RootElement.GetProperty("cue").GetProperty("target").GetString());
    }
}
