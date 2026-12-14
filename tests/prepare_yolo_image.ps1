param(
  [Parameter(Mandatory = $true)][string]$ImagePath,
  [Parameter(Mandatory = $true)][string]$OutputPath
)

$source = @'
using System;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;

public static class YoloImageInput {
  public static void Convert(string imagePath, string outputPath) {
    using (var input = new Bitmap(imagePath))
    using (var canvas = new Bitmap(640, 640, PixelFormat.Format32bppArgb)) {
      int width = (int)Math.Round(input.Width * Math.Min(640.0 / input.Width, 640.0 / input.Height), MidpointRounding.AwayFromZero);
      int height = (int)Math.Round(input.Height * Math.Min(640.0 / input.Width, 640.0 / input.Height), MidpointRounding.AwayFromZero);
      int left = (640 - width) / 2;
      int top = (640 - height) / 2;
      using (var graphics = Graphics.FromImage(canvas)) {
        graphics.Clear(Color.FromArgb(114, 114, 114));
        graphics.InterpolationMode = InterpolationMode.HighQualityBilinear;
        graphics.PixelOffsetMode = PixelOffsetMode.Half;
        graphics.DrawImage(input, new Rectangle(left, top, width, height));
      }
      var rect = new Rectangle(0, 0, 640, 640);
      var data = canvas.LockBits(rect, ImageLockMode.ReadOnly, PixelFormat.Format32bppArgb);
      try {
        var plane = new float[640 * 640];
        var row = new byte[Math.Abs(data.Stride)];
        using (var stream = new FileStream(outputPath, FileMode.Create, FileAccess.Write))
        using (var writer = new BinaryWriter(stream)) {
          for (int channel = 0; channel < 3; ++channel) {
            for (int y = 0; y < 640; ++y) {
              Marshal.Copy(IntPtr.Add(data.Scan0, y * data.Stride), row, 0, row.Length);
              for (int x = 0; x < 640; ++x) {
                int offset = x * 4 + (channel == 0 ? 2 : channel == 1 ? 1 : 0);
                plane[y * 640 + x] = row[offset] / 255.0f;
              }
            }
            foreach (float value in plane) writer.Write(value);
          }
        }
      } finally {
        canvas.UnlockBits(data);
      }
      Console.WriteLine("Prepared RGB NCHW FP32 [1,3,640,640], letterbox=114, normalized=[0,1], resized={0}x{1}, pad_left={2}, pad_top={3}", width, height, left, top);
    }
  }
}
'@

Add-Type -TypeDefinition $source -ReferencedAssemblies System.Drawing
[YoloImageInput]::Convert((Resolve-Path $ImagePath).Path, [IO.Path]::GetFullPath($OutputPath))
