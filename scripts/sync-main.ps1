#Requires -Version 5.1
<#
.SYNOPSIS
Safely sync this SearchLibrium checkout with origin/main.

.DESCRIPTION
The script only fast-forwards main. It refuses to run on another branch, on a
detached HEAD, while a merge/rebase/cherry-pick is in progress, or when main
has local commits that are not on origin/main. Local tracked changes are saved
in a named stash and restored after the fast-forward. The staged/unstaged split
is not preserved: a clean restore returns staged content as unstaged.

If restoring the stash conflicts, the stash is left in place for you to resolve;
nothing is reset, cleaned, rebased, or force-pushed. Run the script from the
SearchLibrium checkout (any subdirectory works); it never switches branches.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File .\scripts\sync-main.ps1
#>

[CmdletBinding()]
param()

Set-StrictMode -Version 3.0
$ErrorActionPreference = 'Stop'

function Invoke-Git {
    param(
        [Parameter(Mandatory = $true)]
        [string[]] $Arguments
    )

    # Windows PowerShell 5.1 can promote redirected native stderr to a
    # terminating NativeCommandError even when Git succeeds (git fetch writes
    # its summary to stderr). Relax the preference only around the native call,
    # then decide success from $LASTEXITCODE.
    $previousErrorActionPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $gitExitCode = 1
    try {
        $output = & git @Arguments 2>&1
        $gitExitCode = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }

    if ($gitExitCode -ne 0) {
        $text = ($output | ForEach-Object { "$_" }) -join [Environment]::NewLine
        throw ("git {0} failed (exit {1}).{2}{3}" -f `
            ($Arguments -join ' '), $gitExitCode, [Environment]::NewLine, $text)
    }
    return $output
}

function Get-GitText {
    param(
        [Parameter(Mandatory = $true)]
        [string[]] $Arguments
    )

    return ((Invoke-Git -Arguments $Arguments) -join "`n").Trim()
}

function Show-Summary {
    param(
        [Parameter(Mandatory = $true)]
        [string] $RepositoryRoot
    )

    $head = Get-GitText -Arguments @('rev-parse', '--short', 'HEAD')
    $versionFile = Join-Path $RepositoryRoot 'src/SearchLibrium/version.txt'
    Write-Host ""
    Write-Host "Synced main at $head."
    if (Test-Path -LiteralPath $versionFile) {
        Write-Host ("Repository version: " + (Get-Content -LiteralPath $versionFile -Raw).Trim())
    }

    $status = Get-GitText -Arguments @('status', '--porcelain')
    if ($status) {
        Write-Host ""
        Write-Host "Working tree changes now present:"
        Write-Host $status
    }
}

$exitCode = 0
$stashed = $false
$stashSha = $null
$repositoryRoot = $null

try {
    $insideWorkTree = Get-GitText -Arguments @('rev-parse', '--is-inside-work-tree')
    if ($insideWorkTree -ne 'true') {
        throw 'Run this script inside the SearchLibrium Git checkout.'
    }

    $repositoryRoot = Get-GitText -Arguments @('rev-parse', '--show-toplevel')
    Set-Location -LiteralPath $repositoryRoot
    Write-Host "Repository: $repositoryRoot"

    $branch = Get-GitText -Arguments @('rev-parse', '--abbrev-ref', 'HEAD')
    if ($branch -ne 'main') {
        throw "Current branch is '$branch', not 'main'. Switch to main and rerun; this script never switches branches automatically."
    }

    $gitDir = Get-GitText -Arguments @('rev-parse', '--git-dir')
    foreach ($marker in @('MERGE_HEAD', 'CHERRY_PICK_HEAD', 'REVERT_HEAD', 'rebase-merge', 'rebase-apply')) {
        if (Test-Path -LiteralPath (Join-Path $gitDir $marker)) {
            throw "A Git operation is in progress ($marker). Finish or abort it before syncing."
        }
    }

    $unmerged = Get-GitText -Arguments @('diff', '--name-only', '--diff-filter=U')
    if ($unmerged) {
        throw "There are unresolved merge conflicts. Resolve them before syncing."
    }

    Write-Host "Fetching origin/main..."
    Invoke-Git -Arguments @('fetch', '--prune', 'origin', 'main') | Out-Null
    Invoke-Git -Arguments @('rev-parse', '--verify', 'origin/main') | Out-Null

    $localOnly = [int](Get-GitText -Arguments @('rev-list', '--count', 'origin/main..HEAD'))
    if ($localOnly -gt 0) {
        throw "Local main has $localOnly commit(s) not on origin/main. This script will not rebase, merge, or reset them; handle those commits manually."
    }

    $behind = [int](Get-GitText -Arguments @('rev-list', '--count', 'HEAD..origin/main'))
    if ($behind -eq 0) {
        Write-Host "Already up to date with origin/main; no changes made."
    }
    else {
        $dirty = Get-GitText -Arguments @('status', '--porcelain')
        $trackedDirty = Get-GitText -Arguments @('status', '--porcelain', '--untracked-files=no')
        if ($trackedDirty) {
            $stashMessage = 'sync-main ' + (Get-Date -Format 'yyyy-MM-ddTHH:mm:ssK')
            Invoke-Git -Arguments @('stash', 'push', '-m', $stashMessage) | Out-Null
            $stashSha = Get-GitText -Arguments @('rev-parse', 'refs/stash')
            $stashed = $true
            Write-Host "Saved local changes in stash: $stashMessage"
        }
        elseif ($dirty) {
            Write-Host 'Only untracked files are present; leaving them in place.'
        }

        Write-Host "Fast-forwarding main by $behind commit(s)..."
        Invoke-Git -Arguments @('merge', '--ff-only', 'origin/main') |
            ForEach-Object { Write-Host $_ }
    }
}
catch {
    Write-Host ""
    Write-Host ("ERROR: " + $_.Exception.Message) -ForegroundColor Red
    $exitCode = 1
}
finally {
    if ($stashed) {
        $currentStashSha = Get-GitText -Arguments @('rev-parse', 'refs/stash')
        if ($currentStashSha -ne $stashSha) {
            Write-Host "ERROR: The stash stack changed unexpectedly; your stash was not popped." -ForegroundColor Red
            Write-Host "Inspect it with: git stash list"
            $exitCode = 1
        }
        else {
            try {
                Invoke-Git -Arguments @('stash', 'pop', 'stash@{0}') |
                    ForEach-Object { Write-Host $_ }
                Write-Host "Restored local changes from stash."
            }
            catch {
                Write-Host ""
                Write-Host "ERROR: Could not restore the stash cleanly." -ForegroundColor Red
                Write-Host "The stash was retained; inspect it with: git stash list"
                Write-Host "Resolve any conflicts, then drop the stash once you are satisfied."
                $exitCode = 1
            }
        }
    }
}

if ($exitCode -ne 0) {
    exit $exitCode
}

Show-Summary -RepositoryRoot $repositoryRoot
