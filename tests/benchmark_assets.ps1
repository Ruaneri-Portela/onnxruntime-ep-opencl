param(
  [string]$Assets = 'E:\Misa\models\assets',
  [string]$Build = "$PSScriptRoot\..\build",
  [string]$Downloads = "$HOME\Downloads",
  [string[]]$Models = @('vertical','horizontal','best'),
  [string[]]$Vendors = @('10de','8086'),
  [switch]$Int8,
  [switch]$OnlyInt8,
  [switch]$WebGPU
)
$Build = (Resolve-Path $Build -ErrorAction Stop).Path
$ort = "$Downloads\onnxruntime-win-x64-1.32.0\lib"
$wg = "$Downloads\onnxruntime_ep_webgpu-0.6.0-py3-none-win_amd64\onnxruntime_ep_webgpu"
$env:PATH = "C:\msys64\ucrt64\bin;$wg;$wg\D3D12;$ort;$env:PATH"
$env:D3D12SDKPath = "$wg\D3D12"
$env:OPENCL_EP_RESIDENT = '1'
$failures = @()
foreach ($name in $Models) {
  $ocr = $name -in 'vertical','horizontal'
  $base = if ($ocr) {"$Assets\$name\$name"} else {"$Assets\$name"}
  $suffix = if ($ocr) {'_int8v2'} else {'_int8v3'}
  $paths = @("$base.onnx")
  if ($OnlyInt8) { $paths = @("$base$suffix.onnx") }
  elseif ($Int8) { $paths += "$base$suffix.onnx" }
  $mode = if ($ocr) {'ocr'} else {'disable-graph-optimization'}
  $inputPath = "$Build\yolo_render_input.f32"
  if ($ocr) {
    # Deterministic grayscale strokes, [-1,1], NCHW batch 1.
    $inputPath = "$Build\ocr_smoke.f32"
    $writer = [IO.BinaryWriter]::new([IO.File]::Create($inputPath))
    try {
      foreach ($i in 0..3199) {
        $writer.Write([single]([math]::Sin($i * 0.47) * [math]::Cos($i * 0.003)))
      }
    } finally { $writer.Dispose() }
  }
  foreach ($path in $paths) {
    foreach ($vendor in $Vendors) {
      $dll = "$Build\libonnxruntime_providers_opencl.dll"
      $adapter = 'opencl'
      if ($WebGPU) {
        $dll = "$wg\onnxruntime_providers_webgpu.dll"
        $adapter = if ($vendor -eq '10de') {'0'} else {'1'}
      }
      Write-Output "Testing $path vendor=$vendor"
      & "$Build\gpu_baseline_smoke.exe" "$ort\onnxruntime.dll" $dll $path $inputPath $vendor $adapter $mode
      if ($LASTEXITCODE) { $failures += "$path ($vendor) code=$LASTEXITCODE" }
    }
  }
}
if ($failures.Count) { throw ($failures -join "`n") }
