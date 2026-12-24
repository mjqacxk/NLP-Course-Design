function Write-QueueSnapshot {
    param([string]$Path, [object]$Value, [string]$WriterId, [int]$MaxAttempts = 10)
    $temporary = $Path + '.tmp.' + $WriterId
    $payload = $Value | ConvertTo-Json -Depth 8
    for ($attempt = 0; $attempt -lt $MaxAttempts; $attempt++) {
        try {
            [IO.File]::WriteAllText($temporary, $payload, [Text.UTF8Encoding]::new($false))
            if ([IO.File]::Exists($Path)) {
                [IO.File]::Replace($temporary, $Path, [NullString]::Value)
            } else {
                [IO.File]::Move($temporary, $Path)
            }
            return $true
        } catch {
            $lastError = $_.Exception.Message
            Start-Sleep -Milliseconds ([Math]::Min(200, 20 * ($attempt + 1)))
        }
    }
    # A UI reader briefly denying replacement must never orphan a live model
    # worker. The latest complete snapshot remains in this writer's temp file.
    Write-Warning ('Progress snapshot deferred; inference continues: ' + $lastError)
    return $false
}
