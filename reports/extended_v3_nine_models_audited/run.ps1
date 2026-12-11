param([string]$Python = "python")
$ErrorActionPreference = 'Stop'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:HF_HUB_OFFLINE = '1'
function Invoke-StudyStage([string]$Stage, [string[]]$Arguments = @()) {
    & $Python -u (Join-Path $PSScriptRoot ("code/" + $Stage + ".py")) @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Stage failed ($LASTEXITCODE): $Stage" }
}
if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'FREEZE.json')) {
    & $Python (Join-Path $PSScriptRoot 'code/check_frozen.py')
    exit $LASTEXITCODE
}
Invoke-StudyStage 'protocol'
Invoke-StudyStage 'data_audit'
Invoke-StudyStage 'verify_sources'
Invoke-StudyStage 'features'
Invoke-StudyStage 'heads'
Invoke-StudyStage 'reproduce'
Invoke-StudyStage 'finish_evaluations'
Invoke-StudyStage 'summaries'
Invoke-StudyStage 'historical_contrasts'
foreach ($SessionNumber in 1,2,3) { Invoke-StudyStage 'benchmark' @("$SessionNumber") }
foreach ($Stage in 'verify','verify_selection','verify_derived','efficiency','figures','report','freeze','package') { Invoke-StudyStage $Stage }

