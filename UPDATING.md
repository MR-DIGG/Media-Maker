# Getting the newest MediaMaker.exe

Every change to the `main` branch makes GitHub build a fresh **MediaMaker.exe** (see
`.github/workflows/build.yml`). The build runs the tests, checks that the exe starts and shows its web
page, and then puts the exe on the **latest** release:

    https://github.com/MR-DIGG/Media-Maker/releases/tag/latest

The repository is private, so the download needs a signed-in GitHub account.

## What "update" means

Ian says **"update"** → Claude:

1. Checks the newest successful run of *Build MediaMaker.exe* and downloads `MediaMaker.exe` from the
   `latest` release, for example:

       id=$(gh api repos/MR-DIGG/Media-Maker/releases/tags/latest \
              --jq '.assets[] | select(.name=="MediaMaker.exe") | .id')
       gh api -H "Accept: application/octet-stream" \
          repos/MR-DIGG/Media-Maker/releases/assets/$id > MediaMaker.exe

2. Copies it into the app folder on Ian's PC
   (`C:\Users\iguth\Documents\Claude\Projects\Media Maker`) using folder access, after first moving the
   current `MediaMaker.exe` into `old-source\exe-backups\MediaMaker-<date>.exe`. Nothing is deleted.

Close Media Maker before updating, or Windows won't let the old exe be replaced.

## The app folder on the PC

    Media Maker\
      MediaMaker.exe      double-click: starts ComfyUI + the web UI (http://127.0.0.1:8765)
      mm.bat              command line shortcut, e.g.  mm gen "a cat"   (runs MediaMaker.exe)
      profiles.yaml       model list (the exe uses this copy if present, else its built-in one)
      settings.yaml       personal settings (not on GitHub)
      models\  outputs\  inputs\  ComfyUI\    (not on GitHub)
      old-source\         the old Python source files and backups, kept for reference

`MediaMaker.exe <command>` takes the same commands as `python mediamaker.py <command>`
(`setup`, `doctor`, `models`, `gen`, `video`, `ui`, ...). With no command it opens the web UI.

## Building by hand (optional)

    pip install -r requirements-build.txt
    pyinstaller MediaMaker.spec        # -> dist\MediaMaker.exe
