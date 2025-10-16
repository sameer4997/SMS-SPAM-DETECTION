# download_dataset.py
import pandas as pd
import sys

def try_download(url):
    try:
        df = pd.read_table(url, header=None, names=["label", "message"])
        return df
    except Exception as e:
        print(f"Download failed from {url}: {e}")
        return None

def main():
    urls = [
        "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
        # fallback mirrors (if first fails)
        "https://raw.githubusercontent.com/abloedorn/machine-learning-experiments/master/data/sms.tsv",
        "https://raw.githubusercontent.com/ahmedbesbes/Spam-Filtering/master/SMSSpamCollection"
    ]

    df = None
    for u in urls:
        print("Trying:", u)
        df = try_download(u)
        if df is not None:
            break

    if df is None:
        print("All downloads failed. Check your internet or try a different machine.")
        sys.exit(1)

    # Some mirrors may use tab-separated single column, ensure we have two columns
    # If the DataFrame has one column with combined values, try splitting on tab
    if df.shape[1] == 1:
        # attempt splitting the single column by tab or space
        col0 = df.iloc[:, 0].astype(str)
        split = col0.str.split(r'\t| {2,}|\s{1}', n=1, expand=True)
        if split.shape[1] >= 2:
            df = pd.DataFrame({'label': split[0], 'message': split[1]})
        else:
            print("Could not parse downloaded file into (label, message).")
            sys.exit(1)

    # save as spam.csv with latin1 encoding (safe for many Windows setups)
    out = "spam.csv"
    df.to_csv(out, index=False, encoding="latin1")
    print(f"✅ Saved {out}  (rows: {len(df)})")
    print(df.head())

if __name__ == "__main__":
    main()
