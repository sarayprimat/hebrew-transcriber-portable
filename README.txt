תמלול עברית + אנגלית ללא אינטרנט וללא התקנה
==============================================

דרישות: Windows 10/11 ‏64-bit, ‏8GB RAM לפחות. לא צריך להתקין Python או שום דבר אחר.

שימוש:
  1. להעתיק את כל התיקייה למחשב (או להריץ מדיסק און קי).
  2. לגרור קובץ שמע (wav / mp3 / m4a / flac ...) על transcribe.bat
     - אפשר לגרור כמה קבצים יחד.
  3. התמלול מוצג בחלון ונשמר ליד קובץ השמע בשם  <שם הקובץ>.transcript.txt
     כל שורה מסומנת בדובר (דובר 1, דובר 2 ...). מספר הדוברים מזוהה אוטומטית.

משורת פקודה:
  transcribe.bat "C:\path\to\recording.wav"                  זיהוי דוברים אוטומטי
  transcribe.bat --speakers 3 "C:\path\to\recording.wav"     כשמספר הדוברים ידוע
  transcribe.bat --no-speakers "C:\path\to\recording.wav"    תמלול בלבד
  transcribe.bat --accurate "C:\path\to\recording.wav"

הפרדת דוברים: 3D-Speaker CAM++ (Apache-2.0, ‏27MB) + חלונות קול וקיבוץ.
  - דובר 1 = מי שמדבר ראשון.
  - כשמדברים בדיוק באותו זמן, כל רגע משויך לדובר אחד.

מודל: ivrit-ai/whisper-large-v3-turbo-ct2 (Apache-2.0)
מצב --accurate דורש להוסיף את התיקייה models\whisper-large-v3-he-ivrit
(ivrit-ai/whisper-large-v3-ct2, כ-3GB). הוא איטי יותר ולא היה מדויק יותר בבדיקות.

מבנה:
  python\   - Python 3.12 נייד + ספריות (faster-whisper, ctranslate2, onnxruntime, av, sherpa-onnx)
  models\   - מודל התמלול + models\speaker (מודל הדוברים)
  app\      - הסקריפט
