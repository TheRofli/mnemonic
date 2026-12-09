$ErrorActionPreference = "Continue"
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$out = "D:\Research\moe-ssd-cpu\experiments\step29_updates_diagrams_2026-12-09\png"
New-Item -ItemType Directory -Force $out | Out-Null
$svgs = @(Get-ChildItem D:\Research\moe-ssd-cpu\assets\diagrams\*.svg) + @(Get-ChildItem D:\Research\mneme-kv\assets\diagrams\*.svg)
foreach ($s in $svgs) {
  $h = [int]([regex]::Match((Get-Content $s.FullName -Raw), 'height="(\d+)"').Groups[1].Value)
  $bg = if ($s.Name -like "*-dark.svg") { "#0d1117" } else { "#ffffff" }
  $html = Join-Path $out ($s.BaseName + ".html")
  $uri = ([System.Uri]$s.FullName).AbsoluteUri
  "<html><body style='margin:0;background:$bg'><img src='$uri' width='1000' height='$h'></body></html>" | Out-File -Encoding utf8 $html
  $png = Join-Path $out ($s.BaseName + ".png")
  & $edge --headless=new --disable-gpu --hide-scrollbars --force-device-scale-factor=1 --window-size=1000,$h --screenshot="$png" ([System.Uri]$html).AbsoluteUri 2>$null | Out-Null
  Start-Sleep -Milliseconds 300
  "{0} {1}" -f $png, (Test-Path $png)
}
