# DocuMind AI – updated files

1. Back up your current project files.
2. Replace `app.py`, `mongodb.py`, `auth.py`, `styles.py`, `requirements.txt`, and `.gitignore` with the files in this folder.
3. Keep your existing `.env` file private; do not replace it with this package.
4. In `.env`, use:

```env
GEMINI_API_KEY=your_real_key
GEMINI_MODEL=gemini-3.8-flash
MONGO_URI=mongodb+srv://DB_USERNAME:URL_ENCODED_PASSWORD@YOUR_CLUSTER.mongodb.net/?retryWrites=true&w=majority
```

`DB_USERNAME` must be the Atlas **Database Access** user. If its password contains reserved URI characters (for example `@`, `:`, `/`, `?`, `#`, `[`, `]`, or `%`), URL-encode the password before placing it in the URI. Do not paste credentials into chat or GitHub.

5. In the project terminal with the virtual environment activated, run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

6. If MongoDB reports `bad auth`, reset the Atlas Database Access user's password and update only the `MONGO_URI` value. Code cannot repair an incorrect database username/password. If TLS fails, check Atlas Network Access and whether your network/firewall allows TLS connections to the cluster.

The package does not contain `.env` or any API/database secrets.
