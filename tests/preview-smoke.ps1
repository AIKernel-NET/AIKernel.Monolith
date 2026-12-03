#Requires -Version 7.4
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$BonsaiCheckpoint,
    [Parameter(Mandatory)] [string]$RegistrationProfile,
    [Parameter(Mandatory)] [string]$EmbeddingDirectory,
    [Parameter(Mandatory)] [string]$OutputDirectory,
    [string]$PreviewDll = (Join-Path $PSScriptRoot '../src/AIKernel.Monolith.Preview/bin/Release/net10.0/AIKernel.Monolith.dll'),
    [string]$DotNet = 'dotnet'
)

$ErrorActionPreference = 'Stop'
$PreviewDll = (Resolve-Path -LiteralPath $PreviewDll).Path
$OutputDirectory = [IO.Path]::GetFullPath($OutputDirectory)

$root=Join-Path $OutputDirectory ('run-' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss') + '-' + [Guid]::NewGuid().ToString('N').Substring(0, 7))
$cfg="$root/config"
$models="$root/models"
foreach ($part in @($cfg,"$root/vfs","$root/capabilities","$models/bonsai","$models/e5")) {
    $null=New-Item -ItemType Directory -Path $part -Force
}
Copy-Item -LiteralPath $BonsaiCheckpoint -Destination "$models/bonsai/Bonsai-1.7B-Q1_0.gguf"
foreach ($file in @('model.onnx','tokenizer.json')) {
    Copy-Item -LiteralPath (Join-Path $EmbeddingDirectory $file) -Destination "$models/e5/$file"
}
Copy-Item -LiteralPath $RegistrationProfile -Destination "$cfg/bonsai.json"
$listener=[Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback,0)
$listener.Start()
$port=([Net.IPEndPoint]$listener.LocalEndpoint).Port
$listener.Stop()
$url="http://127.0.0.1:$port"
@{
    Monolith=@{ListenUrl=$url;DebugChatEnabled=$true}
    Inference=@{
        ModelId='bonsai-1.7b';ModelFile='bonsai/Bonsai-1.7B-Q1_0.gguf';RegistrationFile='./bonsai.json'
        HostResidentMiB=3072;RamWeightCacheMiB=384;RuntimeReserveMiB=512
        SystemPrompt='入力文から会議の開催地を抜き出し、地名のみを回答してください。'
    }
    Embedding=@{ModelDirectory='e5';CpuThreads=2}
} | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath "$cfg/appsettings.json" -Encoding utf8
$token=[Guid]::NewGuid().ToString('N')
$headers=@{Authorization="Bearer $token"}
$childEnvironment=@{
    AIKERNEL_API_KEY=$token
    AIKERNEL_CPU_GEMV='auto'
    AIKERNEL_CONFIG_ROOT=$cfg
    AIKERNEL_MODEL_ROOT=$models
    AIKERNEL_VFS_ROOT="$root/vfs"
    AIKERNEL_CAPABILITY_ROOT="$root/capabilities"
}
$process=Start-Process -FilePath $DotNet -ArgumentList @('"' + $PreviewDll + '"') -Environment $childEnvironment -WindowStyle Hidden -PassThru -RedirectStandardOutput "$root/host.stdout.log" -RedirectStandardError "$root/host.stderr.log"
"verificationRun=$root"
function Read-Audit {
    @(Get-Content -LiteralPath "$cfg/inference-audit.jsonl" -Encoding utf8 | ForEach-Object { ConvertFrom-Json $_ })
}
function Invoke-Api([string]$path,$body=$null) {
    if ($null -eq $body) { return Invoke-WebRequest -Uri "$url$path" -Headers $headers -TimeoutSec 6 -SkipHttpErrorCheck }
    Invoke-WebRequest -Uri "$url$path" -Headers $headers -Method Post -ContentType 'application/json; charset=utf-8' -Body ($body | ConvertTo-Json -Depth 15 -Compress) -SkipHttpErrorCheck -TimeoutSec 360
}
function Invoke-Mcp([string]$method,$params,[int]$id,[string]$protocol='',[switch]$AllowToolError) {
    $h=@{Authorization=$headers.Authorization;Accept='application/json, text/event-stream'}
    if ($protocol) { $h['MCP-Protocol-Version']=$protocol }
    $r=Invoke-WebRequest -Uri "$url/mcp" -Headers $h -Method Post -ContentType 'application/json; charset=utf-8' -Body (@{jsonrpc='2.0';id=$id;method=$method;params=$params} | ConvertTo-Json -Depth 14 -Compress) -SkipHttpErrorCheck -TimeoutSec 360
    if ($r.StatusCode -ne 200) { throw "MCP $method HTTP $($r.StatusCode)" }
    $json=if($r.Content -match '(?m)^data: ([^\r\n]+)') { $Matches[1] } else { $r.Content }
    $result=ConvertFrom-Json $json
    if ($result.error -or $null -eq $result.result -or ($result.result.isError -and !$AllowToolError)) { throw "MCP $method failed: $json" }
    $result.result
}
try {
    $healthy=$false
    for($i=0;$i -lt 80;$i++) {
        $process.Refresh()
        if ($process.HasExited) {
            Get-Content -LiteralPath "$root/host.stderr.log" -Tail 35
            Get-Content -LiteralPath "$root/host.stdout.log" -Tail 35
            throw "The preview stopped before health check ($($process.ExitCode))"
        }
        try {
            $health=Invoke-Api '/health'
            if ($health.StatusCode -eq 200) { $healthy=$true; break }
        } catch [System.Net.Http.HttpRequestException] { }
        Start-Sleep -Seconds 2
    }
    if (!$healthy) { throw 'Preview did not become healthy' }
    $audit=Read-Audit
    $selected=@($audit | Where-Object { $_.EventType -eq 'model.placement' -and $_.Metadata.event_name -eq 'Selected' })
    if ($selected.Count -ne 1 -or $selected[0].Metadata.event_source -ne 'AIKernel-DensePlacement' -or $selected[0].Metadata.reason -ne 'host-paged weights' -or $selected[0].Metadata.ordinal -ne '-1') {
        $audit | ConvertTo-Json -Depth 6
        throw 'Kernel placement audit was not recorded before readiness'
    }
    $selected[0] | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath "$root/placement.json" -Encoding utf8
    "health=200 placement=$($selected[0].Metadata.backend) reason=$($selected[0].Metadata.reason)"
    $unauthorized=Invoke-WebRequest -Uri "$url/v1/models" -SkipHttpErrorCheck -TimeoutSec 6
    if ($unauthorized.StatusCode -ne 401) { throw 'Authentication gate did not deny a request without a token' }
    $debug=Invoke-WebRequest -Uri "$url/debug/chat" -SkipHttpErrorCheck -TimeoutSec 6
    if ($debug.StatusCode -ne 200 -or $debug.Content -notmatch 'Monolith Debug Chat') { throw 'Enabled debug page unavailable' }
    $catalog=Invoke-Api '/v1/models'
    $modelIds=@(($catalog.Content | ConvertFrom-Json).data.id)
    if($catalog.StatusCode -ne 200 -or $modelIds.Count -ne 2 -or $modelIds[0] -cne 'bonsai-1.7b' -or $modelIds[1] -cne 'intfloat/multilingual-e5-small') { throw 'Unexpected model catalog' }

    $e5=Invoke-Api '/v1/embeddings' @{model='intfloat/multilingual-e5-small';input=@('東京の天気','weather in Tokyo')}
    if ($e5.StatusCode -ne 200) { throw "HTTP embedding failed $($e5.StatusCode) $($e5.Content)" }
    $data=($e5.Content | ConvertFrom-Json).data
    if ($data.Count -ne 2 -or @($data | Where-Object { $_.embedding.Count -ne 384 }).Count) { throw 'E5 embedding shape mismatch' }
    $e5Id = [string]($e5.Headers['X-Request-Id'] | Select-Object -First 1)
    "embedding=200 dimension=384 batch=2 requestId=$e5Id"

    $protocol=(Invoke-Mcp 'initialize' @{protocolVersion='2025-11-25';capabilities=@{};clientInfo=@{name='monolith-check';version='1'}} 1).protocolVersion
    $tools=@((Invoke-Mcp 'tools/list' @{} 2 $protocol).tools.name)
    if ($tools.Count -ne 4 -or $tools -cnotcontains 'chat' -or $tools -cnotcontains 'embed_text' -or $tools -cnotcontains 'list_models' -or $tools -cnotcontains 'settings') { throw 'Unexpected MCP tool list' }
    $settingHash=(Get-FileHash -LiteralPath "$cfg/appsettings.json").Hash
    $mcpSettings=Invoke-Mcp 'tools/call' @{name='settings';arguments=@{}} 12 $protocol
    $active=$mcpSettings.content[0].text | ConvertFrom-Json
    if ($active.modelId -ne 'bonsai-1.7b' -or $active.weightCacheBytes -ne 384MB -or $active.activation -ne 'restart') {
        throw 'MCP active settings do not match startup'
    }
    $write=Invoke-Mcp 'tools/call' @{name='settings';arguments=@{ramBytes=100}} 13 $protocol -AllowToolError
    if (!$write.isError -or (Get-FileHash -LiteralPath "$cfg/appsettings.json").Hash -ne $settingHash) {
        throw 'MCP settings must reject edits'
    }
    'mcpSettings=read-only activeCache=384MiB'
    $mcpEmbed=Invoke-Mcp 'tools/call' @{name='embed_text';arguments=@{model='intfloat/multilingual-e5-small';input=@('東京の天気')}} 3 $protocol
    if (($mcpEmbed.content[0].text | ConvertFrom-Json).data[0].embedding.Count -ne 384) { throw 'MCP embedding shape mismatch' }
    "mcpProtocol=$protocol tools=$($tools -join ',') embeddingDimension=384"

    $message=@{role='user';content="会議は東京で開催します。"+[Environment]::NewLine+"開催地はどこですか？"}
    $chat=Invoke-Api '/v1/chat/completions' @{model='bonsai-1.7b';messages=@($message)}
    if ($chat.StatusCode -ne 200) { throw "HTTP chat failed $($chat.StatusCode) $($chat.Content)" }
    $text=($chat.Content | ConvertFrom-Json).choices[0].message.content
    if ($text -cne '東京') { throw 'Unexpected Bonsai output' }
    $chatId=[string]($chat.Headers['X-Request-Id'] | Select-Object -First 1)
    "chat=200 output=$text requestId=$chatId"

    $mcpChat=Invoke-Mcp 'tools/call' @{name='chat';arguments=@{model='bonsai-1.7b';messages=@($message)}} 4 $protocol
    if (($mcpChat.content[0].text | ConvertFrom-Json).choices[0].message.content -cne '東京') { throw 'Unexpected MCP chat output' }
    "mcpChat=東京"

    $audit=Read-Audit
    $records=@($audit | Where-Object { $_.EventType -eq 'inference.execution' })
    if (@($records | Where-Object { $_.Metadata.request_id -eq $e5Id -and $_.Metadata.backend -eq 'cpu' -and $_.Metadata.dimensions -eq '384' }).Count -ne 1 -or
        @($records | Where-Object { $_.Metadata.request_id -eq $chatId -and $_.Metadata.placement_event_id -eq $selected[0].EventId }).Count -ne 1 -or
        @($records | Where-Object { $_.Metadata.operation -eq 'mcp.chat' -and $_.Metadata.placement_event_id -eq $selected[0].EventId }).Count -ne 1) {
        $records | ConvertTo-Json -Depth 6
        throw 'Inference records do not join to the placement record'
    }
    if ((Get-Content -LiteralPath "$cfg/inference-audit.jsonl" -Raw).Contains($token)) { throw 'Bearer token leaked into audit' }
    "persistentAudit=$cfg/inference-audit.jsonl"
    'acceptance=passed'
} finally {
    $process.Refresh()
    if (!$process.HasExited) { Stop-Process -InputObject $process }
    $process.Dispose()
}
