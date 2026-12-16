# Populate the runtime layout from the checked-in sources without changing existing files.
$ErrorActionPreference='Stop'
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
function Install-Source([string]$from,[string]$to) {
    $src=Join-Path $repo $from
    $dst=Join-Path $repo "NEW/summit/$to"
    if (!(Test-Path -LiteralPath $dst)) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $dst) -Force | Out-Null
        Copy-Item -LiteralPath $src -Destination $dst
    }
    if ((Get-FileHash -LiteralPath $src).Hash -ne (Get-FileHash -LiteralPath $dst).Hash) {
        throw "Different file already present: $dst. Use a clean checkout."
    }
}
foreach ($f in 'build_stage2_refined_device','dznd_k','taizsysimpson_k','sequation','sequationrl') {
    Install-Source "src/dataset_generation/$f.m" "programs/dataset_generation/$f.m"
}
foreach ($f in 'operator_training_common.py','offline_training_sources/FNO/train_fno_n_operator.py',
    'offline_training_sources/U-Net/train_n_operator.py','offline_training_sources/MLP/train_mlp_n_operator.py',
    'offline_training_sources/DeepONet/train_deeponet_n_operator.py') {
    Install-Source "src/reference/study/programs/$f" "programs/$f"
}
Install-Source 'experiments/jcp_revision/exp16_neumann/offline_dataset_case_audit.csv' 'data/derived/offline_dataset_case_audit.csv'
Install-Source 'experiments/jcp_revision/exp16_neumann/selection.csv' 'data/p1_same_state_probe/tables/p1_selection_manifest.csv'
Write-Output 'Neumann runtime layout verified.'
