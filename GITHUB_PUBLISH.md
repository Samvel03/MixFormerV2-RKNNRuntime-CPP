# Publish MixFormerV2 RKNN Runtime C++ to GitHub

## 1. Copy these files into the project root

```bash
cd ~/Desktop/MixFormerV2_rknn

cp /actual/download/location/README.md .
cp /actual/download/location/.gitignore .
cp /actual/download/location/GITHUB_PUBLISH.md .

mkdir -p model out
touch model/.gitkeep out/.gitkeep
```

Do not type `/actual/download/location` literally. Replace it with the directory where the downloaded files exist, or create the files directly in the project directory.

## 2. Check for inherited Git history

```bash
git remote -v 2>/dev/null || true
git log --oneline -3 2>/dev/null || true
```

If the directory points to an unrelated upstream repository, back up its Git metadata:

```bash
OLD_GIT_BACKUP="$HOME/Desktop/MixFormerV2_rknn.git-backup-$(date +%Y%m%d-%H%M%S)"

if [ -d .git ]; then
    mv .git "$OLD_GIT_BACKUP"
    echo "Old Git metadata saved at: $OLD_GIT_BACKUP"
fi
```

## 3. Initialize a clean local repository

```bash
git init
git branch -M main

git config user.name "Samvel03"
git config user.email "samvel.arakelyan03@gmail.com"
```

## 4. Verify ignored files

```bash
git status --short

git check-ignore -v \
    build/main \
    plane.mp4 \
    third_party/rknn/lib/librknnrt.so \
    model/mixformer_v2_fp16.rknn \
    model/mixformer_v2.onnx
```

The source status must not include build output, videos, `third_party`, or model binaries.

## 5. Stage the source repository

```bash
git add \
    CMakeLists.txt \
    README.md \
    GITHUB_PUBLISH.md \
    .gitignore \
    include \
    src \
    model/.gitkeep \
    out/.gitkeep

git diff --cached --name-status
```

## 6. Commit

```bash
git commit -m "Initial MixFormerV2 RKNN Runtime C++ tracker"
```

## 7. Create the GitHub repository

Under GitHub account `Samvel03`, create an empty repository named exactly:

```text
MixFormerV2-RKNNRuntime-CPP
```

Do not initialize it with a README, `.gitignore`, or license.

## 8. Add or correct the remote

```bash
git remote add origin \
    git@github.com:Samvel03/MixFormerV2-RKNNRuntime-CPP.git
```

If `origin` already exists:

```bash
git remote set-url origin \
    git@github.com:Samvel03/MixFormerV2-RKNNRuntime-CPP.git
```

Verify:

```bash
git remote -v
git ls-remote origin
```

## 9. Push

```bash
git push -u origin main
```

If GitHub contains an automatically generated initial commit and the local project should replace it:

```bash
git fetch origin
git push --force-with-lease -u origin main
```

## 10. Verify

```bash
git status
git log --oneline --decorate -3
git remote -v
```
