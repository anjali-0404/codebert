# Local System Setup Guide - CodeBERT Training

## Step 1: Download Python 3.11

**Download link:** https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe

Or visit: https://www.python.org/downloads/release/python-3119/

## Step 2: Install Python 3.11

1. Run the downloaded `python-3.11.9-amd64.exe`
2. **IMPORTANT:** ✅ Check **"Add Python 3.11 to PATH"**
3. ✅ Check **"Install pip"**
4. Click **"Install Now"**
5. Wait for installation to complete

## Step 3: Verify Installation

Open **NEW PowerShell window** and run:
```powershell
py -3.11 --version
```

Should show: `Python 3.11.9`

## Step 4: Install Dependencies

```powershell
cd d:\codebert
py -3.11 -m pip install torch transformers datasets scikit-learn accelerate
```

## Step 5: Run Training

```powershell
py -3.11 train_llm.py
```

Training will take 2-3 minutes and show:
- Loading dependencies
- Creating data files
- Training for 4 epochs
- Evaluation results
- Model saved to `./model/`

## Completed!

Your CodeBERT model will be trained and ready to use for vulnerability detection!
