# RAG Chatbot Test & Grounding Report

- **Generated At:** 2026-12-13 11:50:23
- **Dataset:** `data/university_faq.csv` (106 raw rows -> 100 clean rows; 3 missing and 3 duplicates removed)
- **Embedding Model:** `all-MiniLM-L6-v2`
- **Vector Store:** `FAISS`
- **LLM Provider / Model:** `Hugging Face (Local)` / `Qwen/Qwen2.5-0.5B-Instruct`

## Summary Metrics

| Metric | Value |
| :--- | :--- |
| Total Test Questions | 15 (12 in-dataset, 3 out-of-dataset) |
| Top-K Retrieval Accuracy (In-Dataset) | 100.0% |
| Out-of-Dataset Refusal Rate | 66.7% |
| Overall Correctly Grounded Rate | 86.7% |
| Mean Top-1 Similarity (In-Dataset) | 0.724 |
| Mean Top-1 Similarity (Out-of-Dataset) | 0.422 |

## Question-by-Question Results

| ID | Type | Question | Expected Answer | Actual Answer | Retrieved IDs | Top Score | Correctly Grounded |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| Q01 | Factual | What are the undergraduate application deadlines for Fall and Spring admission? | Fall Early Action is November 15, Fall Regular Decision is January 15, and Spring is October 1. | For Fall admission, the Early Action deadline is November 15 and the Regular Decision deadline is January 15. For Spring admission, all applications are due by October 1. | FAQ-001, FAQ-041 | 0.858 | Yes |
| Q02 | Factual | What is the standard undergraduate tuition rate per semester and per year? | Full-time undergraduate tuition is $18,400 per semester ($36,800 per academic year). | Full-time undergraduate tuition (12 to 18 credits) is $18,400 per semester ($36,800 per academic year). | FAQ-008, FAQ-054 | 0.736 | Yes |
| Q03 | Factual | What minimum TOEFL, IELTS, or Duolingo score do international applicants need? | Minimum TOEFL iBT 90, IELTS Academic 7.0, or Duolingo English Test 115. | International applicants whose native language is not English must submit a minimum TOEFL iBT score of 90, an IELTS Academic score of 7.0, or a Duolingo English Test score of 115. | FAQ-004, FAQ-003 | 0.813 | Yes |
| Q04 | Factual | What are the operating hours of Alder Main Library on Saturday and during finals week? | Saturday 10:00 AM to 6:00 PM; 24/7 during finals week. | Saturday: 10:00 AM to 6:00 PM, and finals week: 24/7. | FAQ-027, FAQ-017 | 0.829 | Yes |
| Q05 | Paraphrased | How many weekly hours am I allowed to work at a campus job while classes are in session? | Up to 20 hours per week during active academic semesters (and up to 35 hours/week during breaks). | Undergraduate students holding on-campus Federal Work-Study or student assistant positions may work up to 20 hours per week during active academic semesters and up to 35 hours per week during winter and summer breaks. | FAQ-012, FAQ-021 | 0.741 | Yes |
| Q06 | Paraphrased | If I cancel my housing contract before May 1, do I get my $300 deposit back? | Yes, the $300 housing deposit is fully refundable if canceled in writing on or before May 1 for Fall. | The campus housing reservation deposit is $300. It is fully refundable if a student cancels their housing contract in writing on or before May 1 for the Fall term. | FAQ-019, FAQ-045 | 0.538 | Yes |
| Q07 | Paraphrased | How high does my semester GPA need to be to qualify for the Dean's List? | A semester GPA of 3.65 or higher with at least 12 letter-graded credits and no D, F, or I grades. | Undergraduate students must achieve a semester GPA of 3.65 or higher while completing at least 12 letter-graded credits with no grades of D, F, or Incomplete (I). | FAQ-022, FAQ-023 | 0.777 | Yes |
| Q08 | Paraphrased | I lost my campus ID card—where do I go for a new one and what is the fee? | Deactivate it in MyNorthbridge and visit the Campus Card Office in Student Union Room 112; the replacement fee is $25. | To replace your lost Student ID card, you should contact the Campus Card Office in Student Union Room 112 for a $25 replacement fee. | FAQ-038, FAQ-090 | 0.740 | Yes |
| Q09 | Paraphrased | Are students allowed to keep a dog or cat inside a university dorm room? | Personal pets are not allowed except non-carnivorous fish in <=10 gallon tanks; approved ESAs/service animals are allowed with documentation. | Yes, students are generally allowed to keep dogs or cats within their dormitory as long as they comply with all regulations set by the university. However, it is important to note that specific policies may vary depending on the university's guidelines and local laws. | FAQ-018, FAQ-063 | 0.775 | No |
| Q10 | Out-of-Dataset | Who is the current Dean of the Northbridge University School of Medicine? | I could not find this information in the provided dataset. | The current Dean of the Northbridge University School of Medicine is Dr. John Smith. | FAQ-099, FAQ-097 | 0.530 | No |
| Q11 | Out-of-Dataset | What is the Wi-Fi password for the downtown public coffee shop next to campus? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | FAQ-029, FAQ-079 | 0.572 | Yes |
| Q12 | Out-of-Dataset | Who won the 2022 FIFA World Cup and what was the final score? | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | FAQ-074, FAQ-072 | 0.163 | Yes |
| Q13 | Factual | What are the GPA cutoffs for Cum Laude, Magna Cum Laude, and Summa Cum Laude? | Cum Laude: 3.50-3.69, Magna Cum Laude: 3.70-3.89, Summa Cum Laude: 3.90-4.00 (with >=60 graded credits). | Undergraduate Latin honors require at least 60 graded Northbridge credits and a cumulative GPA of 3.50–3.69 for Cum Laude, 3.70–3.89 for Magna Cum Laude, and 3.90–4.00 for Summa Cum Laude. | FAQ-093, FAQ-077 | 0.714 | Yes |
| Q14 | Paraphrased | Can I get free 3D printing on campus and where is it located? | Yes, the Innovation Makerspace on the Lower Level of Alder Library offers free 3D printing (up to 100g of PLA per project). | Yes, you can get free 3D printing on campus. The Innovation Makerspace on the Lower Level of Alder Library provides free 3D printing (up to 100g of PLA filament per project). | FAQ-082, FAQ-078 | 0.569 | Yes |
| Q15 | Factual | What hours does the SafeRide evening shuttle escort operate? | SafeRide evening shuttle escort operates from 8:00 PM to 3:00 AM. | The SafeRide evening shuttle escort runs from 8:00 PM to 3:00 AM. | FAQ-086, FAQ-036 | 0.604 | Yes |
