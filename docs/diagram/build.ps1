# Builds docs/img/reasoning/step0.png (overview) to step7.png from reasoning.tex.
$ErrorActionPreference = "Stop"
# TeX reads backslashes as commands, so paths use forward slashes.
$here = $PSScriptRoot -replace "\\", "/"
$out = Join-Path $here "..\img\reasoning"
$build = (Join-Path $env:TEMP "p2p-diagram") -replace "\\", "/"
New-Item -ItemType Directory -Force $out, $build | Out-Null
foreach ($i in 0..7) {
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$build" -jobname="step$i" "\def\which{$i}\input{$here/reasoning.tex}" | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "pdflatex failed on step $i (see $build/step$i.log)" }
    pdftoppm -png -r 150 -singlefile "$build/step$i.pdf" (Join-Path $out "step$i")
}
