# Organize the Downloads folder:
#  - every document (pdf, docx, pptx, txt, ...) lying directly in Downloads is moved into "Ders_Belgeleri"
#  - files whose CONTENT is exactly the same as another file (same SHA256 hash) are moved into
#    "_Silinecek_Kopyalar" so you can check them and delete that folder yourself
#  - programs, installers, zip files, images and sub folders are not touched

$src   = Join-Path $env:USERPROFILE "Downloads"
$dest  = Join-Path $src "Ders_Belgeleri"
$dupes = Join-Path $src "_Silinecek_Kopyalar"
$extensions = @(".pdf", ".docx", ".doc", ".pptx", ".ppt", ".txt", ".md", ".xlsx", ".csv")

New-Item -ItemType Directory -Force -Path $dest | Out-Null
New-Item -ItemType Directory -Force -Path $dupes | Out-Null

# Files WITHOUT " (1)", " (2)" at the end of the name come first,
# so when two files are identical we keep the one with the original name.
$files = Get-ChildItem -LiteralPath $src -File |
    Where-Object { $extensions -contains $_.Extension.ToLower() } |
    Sort-Object @{ Expression = { $_.BaseName -match ' \(\d+\)$' } }, LastWriteTime

$seen = @{}
$moved = 0
$duplicates = 0

foreach ($file in $files) {
    $hash = (Get-FileHash -LiteralPath $file.FullName -Algorithm SHA256).Hash

    if ($seen.ContainsKey($hash)) {
        $target = $dupes
        $duplicates++
        Write-Host "Kopya : $($file.Name)   (ayni icerik: $($seen[$hash]))"
    } else {
        $seen[$hash] = $file.Name
        $target = $dest
        $moved++
    }

    # never overwrite: if the name already exists in the target, add (1), (2) ...
    $destPath = Join-Path $target $file.Name
    $i = 1
    while (Test-Path -LiteralPath $destPath) {
        $destPath = Join-Path $target ("{0} ({1}){2}" -f $file.BaseName, $i, $file.Extension)
        $i++
    }
    Move-Item -LiteralPath $file.FullName -Destination $destPath
}

Write-Host ""
Write-Host "Ders_Belgeleri klasorune tasinan belge : $moved"
Write-Host "Kopya oldugu icin ayrilan dosya        : $duplicates"
Write-Host "Belgeler : $dest"
Write-Host "Kopyalar : $dupes  (icine bakip bu klasoru silebilirsin)"
