# CS423 HW2 - Hough Transform (circles)

Teslim klasörü: `HW2_S033303/` (bu klasör zip'lenip LMS'e yüklenecek).

- `HW2_S033303/HW2_S033303.py` - Problem 1 ve 3 (tüm resimler, sonuçlar `output/`'a)
- `HW2_S033303/HW2_S033303_video.py` - Problem 2 (webcam veya video dosyası)
- `HW2_S033303/HW2_report.pdf` - rapor (kod içermez)
- `report/` - raporun kaynağı (HTML) ve figürleri üreten script; teslime dahil değil
- `HW2-Hough.pdf` - ödev metni

## Kurulum

Mac:
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd HW2_S033303
../.venv/bin/python HW2_S033303.py
../.venv/bin/python HW2_S033303_video.py                      # webcam
../.venv/bin/python HW2_S033303_video.py input/coins_video_1.mp4 gradient
```

Windows:
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
cd HW2_S033303
..\.venv\Scripts\python HW2_S033303.py
..\.venv\Scripts\python HW2_S033303_video.py
```

## Raporu yeniden üretmek
```
cd report
../.venv/bin/python make_figures.py
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --no-pdf-header-footer --print-to-pdf=../HW2_S033303/HW2_report.pdf HW2_report.html
```
