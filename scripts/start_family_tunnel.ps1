<#
.SYNOPSIS
  一键启动「家享诊股」父母手机版 + Cloudflare Tunnel 公网临时 HTTPS 链接。

.EXAMPLE
  # 默认启动父母手机版（公网根路径直接进简化版，且自动锁定专业回测/策略池写接口）
  .\scripts\start_family_tunnel.ps1

  # 如需同时在公网测试专业版（/ 为专业版，/family 为父母版）
  .\scripts\start_family_tunnel.ps1 -Mode pro -Port 8000
#>

param(
    [ValidateSet("family", "pro")]
    [string]$Mode = "family",
    [int]$Port = 8000,
    [string]$Data = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

# 1. 自动加载本机 .env（仅注入当前进程环境，绝不打印密钥）
$EnvFile = Join-Path $RepoRoot ".env"
if (Test-Path $EnvFile) {
    Get-Content $EnvFile -Encoding UTF8 | ForEach-Object {
        $line = $_.Trim()
        if ($line -and -not $line.StartsWith("#") -and $line.Contains("=")) {
            $idx = $line.IndexOf("=")
            $k = $line.Substring(0, $idx).Trim()
            $v = $line.Substring($idx + 1).Trim().Trim('"').Trim("'")
            if ($k -and -not [Environment]::GetEnvironmentVariable($k)) {
                [Environment]::SetEnvironmentVariable($k, $v, "Process")
            }
        }
    }
}

# 2. 检测 cloudflared 是否已安装
$CloudflaredCmd = Get-Command cloudflared -ErrorAction SilentlyContinue
if (-not $CloudflaredCmd) {
    $candidates = @(
        "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
        "$env:ProgramFiles\cloudflared\cloudflared.exe",
        "$env:ProgramFiles\Cloudflare\Cloudflared\cloudflared.exe",
        "${env:ProgramFiles(x86)}\Cloudflare\Cloudflared\cloudflared.exe",
        "$env:LOCALAPPDATA\Microsoft\WinGet\Links\cloudflared.exe"
    )
    foreach ($c in $candidates) {
        if (Test-Path $c) { $CloudflaredCmd = $c; break }
    }
} else {
    $CloudflaredCmd = $CloudflaredCmd.Source
}

if (-not $CloudflaredCmd) {
    Write-Host ""
    Write-Host "[提示] 本机尚未安装 cloudflared，请先在 PowerShell 执行以下任一命令安装：" -ForegroundColor Yellow
    Write-Host "  winget install --id Cloudflare.cloudflared" -ForegroundColor Cyan
    Write-Host "安装完成后重新运行 .\scripts\start_family_tunnel.ps1 即可。" -ForegroundColor Yellow
    exit 1
}

# 3. 准备环境变量（避免本机代理干扰 127.0.0.1 隧道回环）
$env:PYTHONPATH = "src"
$env:NO_PROXY = "127.0.0.1,localhost"
$env:ALPHAFORGE_APP_MODE = $Mode

$pyArgs = @("-m", "alphaforge.web", "--host", "127.0.0.1", "--port", "$Port", "--mode", $Mode)
if ($Data) {
    $pyArgs += @("--data", $Data)
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  家享诊股 · 父母手机版 + Cloudflare Tunnel 一键启动" -ForegroundColor Cyan
Write-Host "  本地服务: http://127.0.0.1:$Port  (模式: $Mode)" -ForegroundColor Gray
if ($env:DEEPSEEK_API_KEY -or $env:OPENAI_API_KEY) {
    Write-Host "  AI 顾问 : 已检测到服务端密钥（父母登录后直接提问，免填 API）" -ForegroundColor Green
} else {
    Write-Host "  AI 顾问 : 未设置 DEEPSEEK_API_KEY（基础红绿灯体检与稳健榜仍完全可用）" -ForegroundColor Yellow
}
Write-Host "  提示    : 启动后把下方 https://xxxx.trycloudflare.com 发微信给父母即可" -ForegroundColor Gray
Write-Host "  退出    : 按 Ctrl+C 将自动同时关闭隧道与本地服务" -ForegroundColor Gray
Write-Host "============================================================" -ForegroundColor Cyan

$serverProc = Start-Process -FilePath "python" -ArgumentList $pyArgs -WorkingDirectory $RepoRoot -PassThru -NoNewWindow
try {
    # 等待本地端口就绪
    $ready = $false
    for ($i = 0; $i -lt 25; $i++) {
        if ($serverProc.HasExited) {
            throw "本地 Web 服务异常退出（退出码 $($serverProc.ExitCode)）。"
        }
        try {
            $tcp = New-Object System.Net.Sockets.TcpClient
            $tcp.Connect("127.0.0.1", $Port)
            $tcp.Close()
            $ready = $true
            break
        } catch {
            Start-Sleep -Milliseconds 400
        }
    }
    if (-not $ready) {
        throw "等待 http://127.0.0.1:$Port 启动超时。"
    }
    Write-Host "[OK] 本地 Web 服务已就绪，正在建立 Cloudflare 公网 HTTPS 隧道..." -ForegroundColor Green
    & $CloudflaredCmd tunnel --url "http://127.0.0.1:$Port"
} finally {
    if ($serverProc -and -not $serverProc.HasExited) {
        Write-Host "`n[清理] 正在关闭本地 Web 服务 (PID $($serverProc.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue
    }
}
