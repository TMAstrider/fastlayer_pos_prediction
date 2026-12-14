$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path

function Read-Result([string]$path) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing result file: $path" }
    return Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
}

function Check-Schema($r, [string]$label) {
    if ($r.schema_version -ne 1) { throw "$label schema_version is not 1" }
    if ($r.status -ne "ok") { throw "$label status is not ok" }
    if (-not $r.model.version) { throw "$label model.version is missing" }
    if (-not $r.model.checkpoint_config_name) { throw "$label model.checkpoint_config_name is missing" }
    if ($r.model.checkpoint_sha256.Length -ne 64) { throw "$label model.checkpoint_sha256 is invalid" }
    if ($r.direction_set.count -ne 256) { throw "$label direction_set.count is not 256" }
    if ($r.direction_set.sha256.Length -ne 64) { throw "$label direction_set.sha256 is invalid" }
    if ($r.process.verification -ne "none_forward_only") { throw "$label process.verification is not none_forward_only" }

    $c = $r.panels.conditioned
    foreach ($field in @("directions", "direction_indices", "score", "predicted_violation_probability")) {
        if ($c.$field.Count -ne 256) { throw "$label $field count is not 256" }
    }
    if ($c.directions[0].Count -ne 3) { throw "$label directions[0] is not a 3-vector" }
    if ([math]::Abs([double]$c.threshold - 0.5) -gt 1e-9) { throw "$label threshold is not 0.5" }
    if ($c.top1_direction_index -ne $c.direction_indices[0]) { throw "$label top1 does not match direction_indices[0]" }
    if ($c.top1_build_up.Count -ne 3) { throw "$label top1_build_up is not a 3-vector" }

    $seen = New-Object 'bool[]' 256
    for ($i = 0; $i -lt 256; $i++) {
        $index = [int]$c.direction_indices[$i]
        if ($index -lt 0 -or $index -gt 255) { throw "$label direction index out of range at $i" }
        if ($seen[$index]) { throw "$label duplicate direction index $index" }
        $seen[$index] = $true
        $v = $c.directions[$i]
        $norm = [math]::Sqrt($v[0] * $v[0] + $v[1] * $v[1] + $v[2] * $v[2])
        if ([math]::Abs($norm - 1.0) -gt 1e-4) { throw "$label direction $i is not a unit vector (norm=$norm)" }
    }

    $feasible = @($c.predicted_violation_probability | Where-Object { $_ -le [double]$c.threshold }).Count
    if ($feasible -ne $c.predicted_feasible_direction_count) {
        throw "$label predicted_feasible_direction_count does not match thresholded probabilities"
    }
    if ($c.has_predicted_feasible -ne ($feasible -gt 0)) { throw "$label has_predicted_feasible is inconsistent" }
}

$empty = Read-Result (Join-Path $root "out\empty\result.json")
$marked = Read-Result (Join-Path $root "out\marked\result.json")
Check-Schema $empty "empty"
Check-Schema $marked "marked"

if ($empty.input.selected_face_count -ne 0) { throw "Empty query selected face count is not 0" }
if ($empty.input.query_mask_point_count -ne 0) { throw "Empty query mask point count is not 0" }
if ($marked.input.selected_face_count -ne 218) { throw "Marked query selected face count is not 218" }
if ($marked.input.query_mask_point_count -le 0) { throw "Marked query mask point count is not positive" }
if ($null -ne $empty.recommended) { throw "forward-only build must not emit recommended" }

Write-Host ""
Write-Host "empty  : PASS, 256 directions, top1 = $($empty.panels.conditioned.direction_indices[0]), feasible = $($empty.panels.conditioned.predicted_feasible_direction_count)"
Write-Host "marked : PASS, 256 directions, top1 = $($marked.panels.conditioned.direction_indices[0]), feasible = $($marked.panels.conditioned.predicted_feasible_direction_count)"
Write-Host "mesh   : $($marked.input.triangle_count) triangles, protected faces = $($marked.input.selected_face_count), mask points = $($marked.input.query_mask_point_count)"
Write-Host "model  : $($marked.model.version) / $($marked.model.checkpoint_sha256.Substring(0, 12))"
Write-Host "schema : PASS, schema_version=1, forward-only, verification=none_forward_only"
