param(
    [string]$Python = "",
    [string]$Config = "training/sft/config.yaml"
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
if (-not $Python) {
    $Python = Join-Path $root ".venv-sft/Scripts/python.exe"
}
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Training Python not found: $Python"
}

Push-Location $root
try {
    & $Python -m training.sft.environment_check
    & $Python -m training.sft.prepare_dataset --tokenizer Qwen/Qwen2.5-1.5B-Instruct --max-length 4096
    & $Python -m pytest training/sft/tests -q
    & $Python -m training.sft.train_sft --config $Config
    & $Python -m training.sft.evaluate `
        --input data/prepared/validation.jsonl `
        --output-dir training/sft/artifacts/final_validation `
        --model Qwen/Qwen2.5-1.5B-Instruct `
        --adapter training/sft/artifacts/sft_adapter
    & $Python -m training.sft.plot_results
    & $Python -m training.sft.validate_artifact `
        --adapter training/sft/artifacts/sft_adapter `
        --val-results training/sft/artifacts/final_validation/val_results.json
}
finally {
    Pop-Location
}

