param(
  [string]$Downloads = "$HOME\Downloads",
  [string]$Build = "$PSScriptRoot\..\build",
  [string[]]$Modes = @("resident","webgpu")
)
$Build = (Resolve-Path $Build -ErrorAction Stop).Path
$ort = "$Downloads\onnxruntime-win-x64-1.32.0\lib"
$wg = "$Downloads\onnxruntime_ep_webgpu-0.6.0-py3-none-win_amd64\onnxruntime_ep_webgpu"
$model = "$Downloads\misa-captureapi-0.2.0-Windows-AMD64\assets\best.onnx"
$image = "$Build\yolo_render_input.f32"
$env:PATH = "C:\msys64\ucrt64\bin;$wg;$wg\D3D12;$ort;$env:PATH"
$env:D3D12SDKPath = "$wg\D3D12"
foreach ($mode in $Modes) {
  Write-Output "Mode: $mode"
  $env:OPENCL_EP_PROFILE = $null
  if ($mode -eq "webgpu") {
    foreach ($index in 0,1) {
      $vendor = @("10de","8086")[$index]
      & "$Build\gpu_baseline_smoke.exe" "$ort\onnxruntime.dll" "$wg\onnxruntime_providers_webgpu.dll" $model $image $vendor $index disable-graph-optimization
      if ($LASTEXITCODE) { exit $LASTEXITCODE }
    }
  } else {
    if ($mode -notin "resident","profile","host") { throw "Unknown mode $mode" }
    $env:OPENCL_EP_RESIDENT = if ($mode -eq "host") {"0"} else {"1"}
    if ($mode -eq "profile") { $env:OPENCL_EP_PROFILE = "1" }
    & "$Build\ep_registration_smoke.exe" "$ort\onnxruntime.dll" "$Build\libonnxruntime_providers_opencl.dll" $model YoloImageNoFallbackNoOptRun $image
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
  }
}
