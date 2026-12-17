# Qualitative Error Analysis Report

Analyzed **6495** total generated samples across **5** variant(s).

## Error Taxonomy Summary (Egyptian-Target Splits)

| run_name             | task         |   total_samples |   lid_failure_pct |   msa_drift_pct |   wrong_dialect_pct |   strong_egy_adi2_ge_0.5_pct |   mean_aldi |   mean_nadi |   mean_adi2 |
|:---------------------|:-------------|----------------:|------------------:|----------------:|--------------------:|-----------------------------:|------------:|------------:|------------:|
| llama                | crosslingual |             299 |          17.0569  |         71.2375 |             9.699   |                       0      |   0.0609639 |    0.144999 |   0.0157089 |
| llama                | monolingual  |             200 |           0       |         64.5    |            10       |                      18.5    |   0.269217  |    0.378893 |   0.189367  |
| llama                | mt           |             400 |           0.5     |         73.5    |            10.75    |                       8.25   |   0.172777  |    0.213759 |   0.0928308 |
| nilechat             | crosslingual |             299 |          10.3679  |         39.1304 |             5.35117 |                      24.4147 |   0.327788  |    0.58748  |   0.28138   |
| nilechat             | monolingual  |             200 |           2       |         17      |            13       |                      50      |   0.569264  |    0.696916 |   0.454284  |
| nilechat             | mt           |             400 |           0       |         65.25   |            11.5     |                      15.25   |   0.235695  |    0.305564 |   0.156121  |
| nilechat_lora        | crosslingual |             299 |          29.7659  |         17.0569 |             1.67224 |                      25.4181 |   0.311899  |    0.592316 |   0.289585  |
| nilechat_lora        | monolingual  |             200 |           0.5     |          5.5    |             4       |                      71.5    |   0.663019  |    0.908187 |   0.610467  |
| nilechat_lora        | mt           |             400 |          41.25    |         38.75   |             3.25    |                       7      |   0.132073  |    0.321833 |   0.101609  |
| nilechat_lora_prompt | crosslingual |             299 |          11.7057  |         24.4147 |             2.00669 |                      30.1003 |   0.39793   |    0.77259  |   0.36385   |
| nilechat_lora_prompt | monolingual  |             200 |           0.5     |          5.5    |             5       |                      65      |   0.631611  |    0.893407 |   0.577322  |
| nilechat_lora_prompt | mt           |             400 |          64       |         24.75   |             1       |                       6.25   |   0.0776067 |    0.193854 |   0.0670304 |
| nilechat_prompt      | crosslingual |             299 |           4.34783 |         13.3779 |             5.01672 |                      50.8361 |   0.524248  |    0.844407 |   0.477512  |
| nilechat_prompt      | monolingual  |             200 |           1       |          5.5    |             6       |                      69.5    |   0.660388  |    0.857009 |   0.588349  |
| nilechat_prompt      | mt           |             400 |           0       |         50.25   |            16.75    |                      21      |   0.331508  |    0.407876 |   0.214102  |

## Sample MSA-Drift Cases (Lowest ALDi among Arabic outputs)

- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.874`, `ADI2=0.000`
  - Prompt: `The following text is from my resume: "Ofﬁce Specialist ● Completed a six-month program focused on Microsoft Office Suite and other widely used business applica`
  - Generation: `سوف أستخدم اللغة المصرية الحديثة في الإجابة على أسئلتك.  من خلال قراءة سيرتك الذاتية، أستطيع أن أرى أنك تمتلك خبرات و مهارات جيدة في مجال Azure. إليك ثلاث أسئلة سوف أستخدمها لتحضيرك لمقابلة سلوكية لمن`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.002`, `ADI2=0.000`
  - Prompt: `Write in Egyptian Arabic. Can you help me learn about options trading? Please give me 50 questions at an easy level. As I answer them, use the notes to keep tra`
  - Generation: `أنا سعيد بمساعدتك في تعلم الخيارات التجارية. سأقدم لك 50 سؤالًا بسهولة، وسأحتفظ بالتقرير على مدار الجلسة.  **سؤال 1:** ما هو الهدف الأساسي من الخيارات التجارية؟ أ) الحصول على ربح ثابت ب) الحصول على رب`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.009`, `ADI2=0.000`
  - Prompt: `Summarize the following article in 500 characters using Egyptian Arabic to answer the question "How does e-commerce propel overconsumption?". Ensure the tone is`
  - Generation: `"كيف يُشجّع التجارة الإلكترونية على الاستهلاك الزائد؟ التجارة الإلكترونية تُشجّع الاستهلاك الزائد من خلال العديد من الأسباب. أولاً: تُشجّع الاستهلاك الزائد من خلال الترويج للسلع التي تُعتبر غير ضرورية`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.006`, `ADI2=0.000`
  - Prompt: `Summarize the following article in 500 characters to answer the question "How does e-commerce propel overconsumption?". Ensure the tone is formal and can be use`
  - Generation: `"يُشكّل التسوق عبر الإنترنت وسيلة رئيسية لزيادة الاستهلاك غير الضروري. يُعتبر هذا بسبب التأثيرات السلبية على البيئة الناجمة عن شحن البضائع، والاستهلاك الزائد للنفط، والاستهلاك الزائد للورق، والاستهلاك`
- **[llama | crosslingual/Cohere]** `ALDi=0.000`, `NADI=0.220`, `ADI2=0.000`
  - Prompt: `Summarize the following article in 500 characters to answer the question "How does e-commerce propel overconsumption?". Ensure the tone is formal and can be use`
  - Generation: `فيما يلي تلخيص للمقال في 500 حروف لجواب السؤال "كيف تسهم التجارة الإلكترونية في زيادة الاستهلاك المفرط؟" باللغة المصرية:  "تجارة الإنترنت تزداد شعبية يوما بعد يوم حول العالم. في عام 2020، كان هناك 256`

## Sample Lowest-chrF++ MT Cases

- **[nilechat | egy-eng/FLORES]** `chrF++=0.000`
  - Reference: `Anyone interested in seeing evidence of the damage to the mummy done during attempts to remove it from the coffin will be disappointed as only the head and shou`
  - Hypothesis: `nan`
- **[nilechat_prompt | egy-eng/FLORES]** `chrF++=0.000`
  - Reference: `Each show would also provide recommendations for books that children should look for when they went to their library.`
  - Hypothesis: `nan`
- **[nilechat_prompt | egy-eng/FLORES]** `chrF++=0.000`
  - Reference: `Former U.S. Speaker of the House Newt Gingrich came in second with 32 percent.`
  - Hypothesis: `nan`
- **[nilechat_prompt | egy-eng/FLORES]** `chrF++=0.000`
  - Reference: `Anyone interested in seeing evidence of the damage to the mummy done during attempts to remove it from the coffin will be disappointed as only the head and shou`
  - Hypothesis: `nan`
- **[nilechat_prompt | egy-eng/FLORES]** `chrF++=0.000`
  - Reference: `For those who enjoy outdoor activities, a trek up the Sea to Sky corridor is essential.`
  - Hypothesis: `nan`
