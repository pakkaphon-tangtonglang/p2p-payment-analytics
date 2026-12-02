# Windows equivalent of `make check` (make is not installed on this machine).
# Stops at the first failing step and returns its exit code.
$ErrorActionPreference = 'Stop'
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

$steps = @(
    @('ruff',         @('-m', 'ruff', 'check', '.')),
    @('ruff format',  @('-m', 'ruff', 'format', '--check', '.')),
    @('pyright',      @('-m', 'pyright', 'src')),
    @('sqlfluff',     @('-m', 'sqlfluff', 'lint', 'sql')),
    @('import-linter',@('-c', 'from importlinter.cli import lint_imports_command as c; c()')),
    @('pytest',       @('-m', 'pytest', '-q')),
    @('pre-commit',   @('-m', 'pre_commit', 'run', '--all-files'))
)

foreach ($s in $steps) {
    Write-Host "== $($s[0])"
    & $py @($s[1])
    if ($LASTEXITCODE -ne 0) {
        Write-Host "FAILED: $($s[0])" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}
Write-Host 'check passed' -ForegroundColor Green
