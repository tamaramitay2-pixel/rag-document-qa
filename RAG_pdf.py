from llama_index.core import VectorStoreIndex, Settings
from llama_index.core import SimpleDirectoryReader
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter

Settings.llm = OpenAI(model="gpt-4.1-mini")
Settings.embed_model = OpenAIEmbedding(model_name="text-embedding-3-small")

Settings.node_parser = SentenceSplitter(
    chunk_size=500,
    chunk_overlap=50
)

documents = SimpleDirectoryReader(
    input_dir=r".\data",
    required_exts=[".pdf"]
).load_data()

print(f"Loaded {len(documents)} document objects")

index = VectorStoreIndex.from_documents(documents)

query_engine = index.as_query_engine(
    similarity_top_k=3
)

response = query_engine.query(
    "Compare how Support Vector Machines and Decision Trees handle high-dimensional data, and explain which visualization method (Box Plot or CDF) would be more effective for identifying outliers before training these models.")

print(response)

#"השווה כיצד מכונות וקטור תמיכה ועצי 
# החלטה מטפלות בנתונים בעלי מימדים גבוהים, והסבר איזו שיטת ויזואליזציה 
# (Box Plot או CDF) תהיה יעילה יותר לזיהוי חריגים לפני אימון מודלים אלה.")

#Decision Trees handle high-dimensional data well, as they can work 
# effectively even when the number of features is large. They split based 
# on a single feature at each node, which allows them to manage 
# high-dimensional spaces without requiring dimensionality reduction. 
# However, they can be prone to overfitting and may have high variance,
#  especially with small changes in data.

#Support Vector Machines (SVMs) are not explicitly discussed in the provided
# context, so their handling of high-dimensional data cannot be compared 
# directly here.     

# Regarding visualization methods for identifying outliers before training, 
# a Box Plot is generally more effective for spotting outliers because it
#  visually highlights data points that fall outside the typical range 
# (e.g., beyond the interquartile range). A Cumulative Distribution Function
#  (CDF) shows the overall distribution but does not explicitly mark outliers,
#  making it less straightforward for outlier detection. Therefore, using
#  a Box Plot would be preferable for identifying outliers prior to training
#  models like Decision Trees.

#עצי החלטה מטפלים היטב בנתונים בעלי מימד גבוה, מכיוון שהם יכולים לעבוד
# ביעילות גם כאשר מספר התכונות גדול. הם מתפצלים על סמך
# מאפיין יחיד בכל צומת, מה שמאפשר להם לנהל
# מרחבים בעלי מימד גבוה מבלי לדרוש הפחתת מימדיות.
# עם זאת, הם יכולים להיות נוטים להתאמת יתר וייתכן שיש להם שונות גבוהה,
# במיוחד עם שינויים קטנים בנתונים.

#מכונות וקטור תמיכה (SVM) אינן נדונות במפורש בהקשר שסופק,
# כך שלא ניתן להשוות את הטיפול שלהן בנתונים בעלי מימד גבוה ישירות כאן.
# בנוגע לשיטות ויזואליזציה לזיהוי חריגים לפני אימון,
# תרשים קופסה הוא בדרך כלל יעיל יותר לאיתור חריגים מכיוון שהוא
# מדגיש ויזואלית נקודות נתונים שנמצאות מחוץ לטווח הטיפוסי
# (למשל, מעבר לטווח הבין-רבעוני). פונקציית התפלגות מצטברת
# (CDF) מציגה את ההתפלגות הכוללת אך אינה מסמנת במפורש חריגים,
# מה שהופך אותה לפחות פשוטה לזיהוי חריגים. לכן, שימוש ב-
# תרשים תיבות יהיה עדיף לזיהוי חריגים לפני אימון מודלים כמו עצי החלטה.