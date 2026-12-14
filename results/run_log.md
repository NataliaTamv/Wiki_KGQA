| id | ημ/νία      | tag                                          | endpoint | αρχείο                    | LLM               | k | N   | F1   | P    | R    | ok/μερ/λάθ/κεν | λ   |
|----|-------------|----------------------------------------------|----------|---------------------------|-------------------|---|-----|------|------|------|----------------|-----|
| 1  | 29/11 19:32 | DevAllQuestionsZeroShot                      | endp2    | dev_questions_all.json    | llama3.1:8b-q8_0  | 0 | 100 | 0.40 | 0.40 | 0.41 | 37/7/22/34     | 125 |
| 2  | 29/11 22:52 | DevAllQuestions3Shot                         | endp2    | dev_questions_all.json    | llama3.1:8b-q8_0  | 3 | 100 | 0.43 | 0.42 | 0.49 | 40/11/18/31    | 105 |
| 3  | 30/11 00:57 | DevAllQuestions8Shot                         | endp2    | dev_questions_all.json    | llama3.1:8b-q8_0  | 8 | 100 | 0.41 | 0.41 | 0.45 | 39/8/24/29     | 124 |
| 4  | 30/11 02:55 | DevAllQuestionsZeroShotB                     | endp2    | dev_questions_all.json    | qwen2.5-coder:14b | 0 | 100 | 0.54 | 0.53 | 0.56 | 50/8/13/29     | 115 |
| 5  | 30/11 10:04 | DevAllQuestions3ShotB                        | endp2    | dev_questions_all.json    | qwen2.5-coder:14b | 3 | 100 | 0.53 | 0.53 | 0.55 | 50/7/20/23     | 118 |
| 6  | 30/11 20:03 | DevAllQuestions8ShotB                        | endp2    | dev_questions_all.json    | qwen2.5-coder:14b | 8 | 100 | 0.56 | 0.57 | 0.59 | 53/9/16/22     | 144 |
| 7  | 30/11 21:43 | DevAllQuestionsZeroShotC                     | endp2    | dev_questions_all.json    | qwen3.5:35b-a3b   | 0 | 100 | 0.37 | 0.37 | 0.38 | 36/3/34/27     | 64  |
| 8  | 30/11 22:44 | DevAllQuestions3ShotC                        | endp2    | dev_questions_all.json    | qwen3.5:35b-a3b   | 3 | 100 | 0.52 | 0.51 | 0.55 | 48/9/19/24     | 59  |
| 9  | 01/12 00:17 | DevAllQuestions8ShotC                        | endp2    | dev_questions_all.json    | qwen3.5:35b-a3b   | 8 | 100 | 0.51 | 0.51 | 0.53 | 47/8/17/28     | 68  |
| 10 | 01/12 12:22 | DevAllQuestions8Shot2Models                  | endp2    | dev_questions_all.json    | qwen2.5-coder:14b | 8 | 100 | 0.58 | 0.59 | 0.61 | 55/9/19/17     | 238 |
| 11 | 02/12 00:26 | TestAllQuestions8Shot2Models                 | endp2    | test_questions_all.json   | qwen2.5-coder:14b | 8 | 75  | 0.29 | 0.29 | 0.32 | 16/14/22/23    | 278 |
| 12 | 08/12 03:04 | DevAllquestionsE                             | endp2    | dev_questions_all.json    | qwen2.5-coder:14b | 8 | 100 | 0.63 | 0.64 | 0.66 | 58/13/20/9     | 348 |
| 13 | 08/12 15:11 | TestAllQuestions8Shot2Models(Ε)              | endp2    | test_questions_all.json   | qwen2.5-coder:14b | 8 | 75  | 0.37 | 0.39 | 0.42 | 19/22/21/13    | 420 |
| 14 | 09/12 01:53 | TestAllQuestions8Shot(noFallback)            | endp2    | test_questions_all.json   | qwen2.5:14b       | 8 | 75  | 0.31 | 0.31 | 0.36 | 17/16/23/19    | 272 |      
| 15 | 13/12 20:31 | DevAllQuestions8Shot2Models(Exec)            | endp2    | dev_questions_all.json    | qwen2.5-coder:14b | 8 | 100 | 0.63 | 0.65 | 0.65 | 58/13/23/6     | 391 |
| 16 | 14/12 06:48 | TestAllQuestions8Shot2Models(Εxec)           | endp2    | dev_questions_all.json    | qwen2.5-coder:14b | 8 | 75  | 0.41 | 0.42 | 0.48 | 22/22/20/11    | 455 |