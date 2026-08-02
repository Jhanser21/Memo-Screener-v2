# JR Memo Intelligence Screener

Responsive Streamlit dashboard that ranks stocks from a financial memo and can analyze any publicly traded ticker.

## Features

- Upload a memo-style PDF and extract stock tables
- Rank companies using FCF yield, growth, valuation, leverage, cash generation, and dividends
- Search any ticker using public Yahoo Finance data
- Separate suitability scores for long-term investing, LEAPS/options, and day trading
- Interactive candlestick chart with EMA 20/50/200
- Dark responsive dashboard designed for desktop, tablet, and mobile
- No API key required

## GitHub / Streamlit deployment

1. Create a new GitHub repository.
2. Upload every file and folder from this project.
3. Open Streamlit Community Cloud.
4. Select the repository and set the main file to `app.py`.
5. Deploy.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Important

The PDF parser is optimized for financial memos that use ticker columns and labeled rows such as FCF, FCF yield, EV/FCF, debt/FCF, revenue growth, and dividend yield. Public market data may be delayed or incomplete. This application is research support, not financial advice.
