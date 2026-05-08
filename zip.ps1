$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$ZipPath = Join-Path $ProjectRoot "HeysoAiForge_code_only.zip"

$ExcludeDirs = @(
    ".git",
    ".venv",
    ".pytest_cache",
    ".claude",
    ".vscode",
    "__pycache__",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "*.egg-info"
)

$ExcludeFiles = @(
    "*.pyc",
    "*.pyo",
    "*.zip",
    ".env",
    ".env.*",
    "*.log"
)

if (Test-Path $ZipPath) {
    Remove-Item $ZipPath -Force
}

$files = Get-ChildItem -Path $ProjectRoot -Recurse -File -Force -ErrorAction SilentlyContinue | Where-Object {
    $relativePath = $_.FullName.Substring($ProjectRoot.Length).TrimStart("\")
    $pathParts = $relativePath -split "\\"

    $excludedDir = $false
    foreach ($dir in $ExcludeDirs) {
        if ($pathParts -contains $dir -or $relativePath -like "$dir\*" -or $relativePath -like "*\$dir\*") {
            $excludedDir = $true
            break
        }
    }

    $excludedFile = $false
    foreach ($pattern in $ExcludeFiles) {
        if ($_.Name -like $pattern) {
            $excludedFile = $true
            break
        }
    }

    -not $excludedDir -and -not $excludedFile
}

if (-not $files) {
    throw "No files found to archive."
}

Compress-Archive -Path $files.FullName -DestinationPath $ZipPath -Force

Write-Host "Created: $ZipPath"
