# PowerShell runner script for Parameter-Efficient Math Reasoning Fine-Tuning

param(
    [ValidateSet("cpu-debug", "gpu-production")]
    [string]$Mode = "cpu-debug",
    [string]$DatasetPath = ""
)

$BaseModelCPU = "Qwen/Qwen2.5-0.5B"
$BaseModelGPU = "Qwen/Qwen2.5-7B"

$DatasetArgs = @()
if ($DatasetPath -and (Test-Path $DatasetPath)) {
    $DatasetArgs = @("--dataset-path", $DatasetPath)
}

if ($Mode -eq "cpu-debug") {
    Write-Host "==========================================" -ForegroundColor Cyan
    Write-Host "STARTING CPU DEBUGGING PIPELINE" -ForegroundColor Cyan
    Write-Host "Running on CPU using $BaseModelCPU" -ForegroundColor Cyan
    Write-Host "==========================================" -ForegroundColor Cyan

    math-sft-train `
        --model-name $BaseModelCPU `
        @DatasetArgs `
        --output-dir "./results_cpu" `
        --epochs 1 `
        --max-steps 5 `
        --batch-size 1 `
        --grad-accum 1 `
        --learning-rate 1e-4 `
        --eval-steps 2 `
        --eval-limit 2 `
        --use-cpu
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`nCPU debugging run completed. To evaluate this adapter:" -ForegroundColor Green
    Write-Host "math-sft-eval --model-name $BaseModelCPU --adapter-path './results_cpu' --limit 3 --use-cpu" -ForegroundColor Yellow
}
elseif ($Mode -eq "gpu-production") {
    Write-Host "==========================================" -ForegroundColor Green
    Write-Host "STARTING GPU QLoRA PRODUCTION PIPELINE" -ForegroundColor Green
    Write-Host "Requires CUDA GPU environment." -ForegroundColor Green
    Write-Host "==========================================" -ForegroundColor Green

    math-sft-train `
        --model-name $BaseModelGPU `
        @DatasetArgs `
        --output-dir "./results_gpu" `
        --epochs 3 `
        --batch-size 2 `
        --grad-accum 8 `
        --learning-rate 2e-4 `
        --lora-r 16 `
        --lora-alpha 32 `
        --load-in-4bit `
        --eval-steps 50 `
        --eval-limit 25
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`nGPU SFT training complete. Merging PEFT adapter into base model..." -ForegroundColor Green
    math-sft-merge `
        --base-model $BaseModelGPU `
        --adapter-path "./results_gpu" `
        --output-path "./results_gpu_merged"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    Write-Host "`nTo evaluate the merged model:" -ForegroundColor Green
    Write-Host "math-sft-eval --model-name './results_gpu_merged'" -ForegroundColor Yellow
}
