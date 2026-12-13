# Q1d-g: Error analysis of the fine-tuned Whisper-small

Model: `openai/whisper-small`, full fine-tune on 5,041 clips (epoch 2 kept), greedy decoding, fp16. Test sets: FLEURS Hindi test (418 utterances, read speech) and our 618 validation clips (conversation). References and outputs in the examples are shown after the same normalisation used for scoring (punctuation removed, lowercased).

Status: Q1d, Q1e and Q1f are done. Q1g is done with two fixes, a number converter and a loop guard (section 5); the loop guard has the larger effect.

## 1. Q1d: sampling strategy

Pool: every utterance with at least one word error after normalisation, taken separately from FLEURS (418 of 418 utterances have an error) and from our validation clips (539 of 618). Each pool was sorted by per-utterance WER (ties broken by id), and **every Nth error was taken, with N = pool size / 25 and a random starting offset (seed 42)**: step 16.72 for FLEURS and 21.56 for validation. This gives 25 utterances per pool, 50 in total, spread evenly from mild to severe errors (sampled WER 0.125 to 0.857 on FLEURS, 0.132 to 2.865 on validation). No example was chosen, skipped or replaced by hand. Sampling code: `notebooks/08_error_sample.ipynb`; the record is `results/error_sample_meta.json`.

## 2. Q1e: error taxonomy

Each of the 50 rows was read and given one primary category (categories emerged from the rows; 15 draft labels were merged into 8). Counts below are by primary label in a 50-row sample, so treat them as rough.

| Category | FLEURS | Val | Total |
|---|---|---|---|
| Spelling: sound-alike letters, marks, variants | 12 | 7 | 19 |
| Words not recovered (rare words, names, unclear speech) | 5 | 5 | 10 |
| Small words: fillers, endings, function words | 1 | 5 | 6 |
| English words in Devanagari | 2 | 3 | 5 |
| Words split or joined | 3 | 1 | 4 |
| Reference or clip problem | 0 | 3 | 3 |
| Numbers written as words | 2 | 0 | 2 |
| Repetition loop | 0 | 1 | 1 |

The two smallest categories (Numbers, Repetition loops) are counted again on the full pools in section 3, because 50 rows under-count them.

### Spelling: sound-alike letters, marks, variants (19 of 50)

The model hears the right word but writes it with different letters or marks. Two sub-types: (a) real mishearings of a sound (क्ष written as च्छ, ढ़ as र, भ as ब), and (b) valid variants that a single-reference WER counts as errors (हाँ/हां, ज़/ज, हैलो/हेलो).

**Example 1: fleurs 345** (WER 0.17)
- Reference: बच्चों के लिए बनी जगह में पिरामिड साउंड एंड लाइट शो सबसे दिलचस्प चीज़ों में से एक है
- Model output: बच्चों के लिए बनी जगह में पिरामिट साउंड एंड लाइट शो सबसे दिलचस चीजों में से एक है
- Errors: [पिरामिड → पिरामिट] [दिलचस्प चीज़ों → दिलचस चीजों]
- Likely cause: d heard as t, the conjunct स्प shortened and the nukta in चीज़ों dropped. Right word, written the way it sounds, not the way it is spelled.

**Example 2: fleurs 109** (WER 0.32)
- Reference: यूएसए जिमनास्टिक्स और यूएसओसी का एक ही लक्ष्य है एथलीटों को सुरक्षित सकारात्मक और सशक्त वातावरण में अपने सपनों का अनुसरण करने के लिए जिमनास्टिक्स और अन्य लोगों के खेल को जितना संभव हो सके उतना सुरक्षित बनाना
- Model output: जिमनास्टिक्स और यूएस ओसी का एक ही लच्छ है इतलीटों को सुरच्छित सकारात्मक और शर्षक तुवातावरर में अपने सपनों का अनुशनवर करने के लिए जिमनास्टिक्स और अने लोगों के खेल को जितना संभा हो सके उतना सुरच्छित बनाना
- Errors: [यूएसए → ∅] [∅ → यूएस] [यूएसओसी → ओसी] [लक्ष्य → लच्छ] [एथलीटों → इतलीटों] [सुरक्षित → सुरच्छित] …
- Likely cause: क्ष is written च्छ three times (लक्ष्य, सुरक्षित twice). A repeated sound-to-letters habit, not random noise.

**Example 3: val 213211_0002** (WER 0.33)
- Reference: पढ़ाई कर रही थी इस कारण मैं सुबह समय पे नहीं उठ पाई तो जल्दी जल्दी पर त्यार होकर तब भी मैं स्टेशन के लिए गई प्लेटफॉर्म पर पहुंची पर ट्रेन मेरे आखों के सामने से ही चली गई मैं
- Model output: परहाई कर दे थी इसका रण मैं सुबह समय पे नहीं होड़ पाई तो जल्दी जल्दी पर त्यार हो करो तभी मैं स्टिक्षन के लिए गए पैटफॉम पर पहुंची पर मेरे आखों के सामने से ही चली गए मैं
- Errors: [पढ़ाई → परहाई] [रही → दे] [इस कारण → इसका रण] [उठ → होड़] [होकर तब भी → हो करो तभी] [स्टेशन → स्टिक्षन] …
- Likely cause: ढ़ heard as र (पढ़ाई→परहाई; the same swap appears in another row, पढ़ते→परते).

**Example 4: fleurs 392** (WER 0.44)
- Reference: वर्तमान में जो कीड़े अपने पंखों को वापस नहीं मोड़ सकते हैं उनमें केवल ड्रैगनफ़्लाई और मेफलीज़ हैं
- Model output: पर तमान में जो कीड़े अपने पंकों को वापस नहीं मोड सकते हैं उनमें केबल ट्रैगन फ्लाय और मैफ्लीज हैं
- Errors: [∅ → पर] [वर्तमान → तमान] [पंखों → पंकों] [मोड़ → मोड] [∅ → केबल] [केवल ड्रैगनफ़्लाई → ट्रैगन फ्लाय] …
- Likely cause: voiced/unvoiced swaps (पंखों→पंकों, केवल→केबल) and a lost nukta (मोड़→मोड).

**Example 5: val 224349_0045** (WER 1.00)
- Reference: हाँ
- Model output: हां
- Errors: [हाँ → हां]
- Likely cause: valid variant (chandrabindu vs anusvara), not a mishearing. The labels themselves mix हाँ, हा and हां, so one-reference WER is arbitrary here.

### Words not recovered (rare words, names, unclear speech) (10 of 50)

The model does not recover the word at all and writes a near-sound string. Text alone cannot separate a rare word from unclear audio, so the two are grouped.

**Example 1: fleurs 91** (WER 0.25)
- Reference: लेकिन भूमध्य रेखा के कुछ ही डिग्री उत्तर में मौजूद अत्यधिक उष्णकटिबंध में होने की वजह से आपको गर्मी हमेशा और तेज़ धूप जब आसमान साफ़ हो जो कि ज़्यादातर होता है का सामना करना पड़ेगा
- Model output: लेकिन भूं मदिरेखा के कुछ ही डिक्री उत्तर में मौजूद अत्यदेख उश्नकाटीबंद में होने की वजह से आपको गर्मी हमेशा और तेस्थ धुप जब आसमान साफ हो जो की ज़्यादातर होता है का सामना करना पड़ेगा
- Errors: [भूमध्य रेखा → भूं मदिरेखा] [डिग्री → डिक्री] [अत्यधिक उष्णकटिबंध → अत्यदेख उश्नकाटीबंद] [तेज़ धूप → तेस्थ धुप] [साफ़ → साफ] [कि → की]
- Likely cause: technical words (भूमध्य रेखा, उष्णकटिबंध) come out as near-sound strings that are not real words. Rare vocabulary, and nothing in the model pulls the output back to a real word.

**Example 2: fleurs 341** (WER 0.86)
- Reference: सत्ताधारी दल साउथ वेस्ट अफ्रीका पीपल आर्गेनाइजेशन स्वापो ने संसदीय चुनाव में बहुमत पाया
- Model output: सत्तादारीदल साउत्वेस्ट अफरीका पीपल ओर्गनाइजेशन सवापो ने संसदिये चुनाओं में भहुम आता आया
- Errors: [सत्ताधारी दल साउथ → सत्तादारीदल साउत्वेस्ट अफरीका] [वेस्ट अफ्रीका → ∅] [आर्गेनाइजेशन स्वापो → ओर्गनाइजेशन सवापो] [संसदीय चुनाव → संसदिये चुनाओं] [∅ → भहुम] [बहुमत पाया → आता आया]
- Likely cause: organisation name and acronym-like words garbled. Proper names are rare in any 10-hour training set.

**Example 3: fleurs 40** (WER 0.38)
- Reference: बाद में उन्हें कैम्ब्रिज में एडेनब्रुक के अस्पताल में स्थानांतरित कर दिया गया
- Model output: बाद में उन्हें कैम्रीज में एड़न रुक के अस्पताल में स्थान नांत्रित कर दिया गया
- Errors: [कैम्ब्रिज → कैम्रीज] [∅ → एड़न] [एडेनब्रुक → रुक] [∅ → स्थान] [स्थानांतरित → नांत्रित]
- Likely cause: place names (कैम्ब्रिज, एडेनब्रुक) garbled, and स्थानांतरित broken into two pieces.

**Example 4: val 8063_0070** (WER 0.60)
- Reference: इसका मतलब यह है कि असंपर्क में रहने का मेरे कहने का मतलब कई लोग होते हैं ना जो एकदम से अपने आप को एकांत में कर लेते हैं नहीं किसी से बात नहीं करना हम कहीं ले नहीं जायेंगे तो यह उनके लिए है मतलब कि हा
- Model output: इस सा मतलब यह है कि बसंप्वत में रहने की रहना मतलब मतलब कहीं लोग होते हैं जो कि अपने आपको पिकान दे में कर लिए नहीं है जी तो बाद नहीं जाते हैं जी नहीं नहीं जाते हैं यह उन्टिल्डी है मतलब कि हम
- Errors: [∅ → इस] [इसका → सा] [असंपर्क → बसंप्वत] [का मेरे कहने → की रहना मतलब] [का → ∅] [कई → कहीं] …
- Likely cause: garbled throughout. From the text alone I cannot tell a rare word from unclear audio.

**Example 5: val 137928_0012** (WER 0.47)
- Reference: डेली कहीं बाहर जाएं जाते हैं और जब हमारी बस छूट जाए तो हमें थोड़ा भी अच्छा नहीं लगता है और काफी अफसोस का अनुभव होता है तो मैं यह मानती हूं कि हम बस से जब छूटे या ट्रेन
- Model output: जैली कहीं बाहर जाए अब जब हमारी बस थोड़ चाहे तो हमें थोड़ ज़ना थोड़ा सभी अच्छा नहीं रखता है और काफी अपसोज कानुभव होता है तो मैं ये मानती हूं कि हम बस से जब थूठे है याप रहे
- Errors: [डेली → जैली] [जाएं जाते → जाए अब] [हैं और → ∅] [छूट जाए → थोड़ चाहे] [∅ → थोड़ ज़ना] [भी → सभी] …
- Likely cause: large stretches garbled in fast conversational speech.

### Small words: fillers, endings, function words (6 of 50)

Short unstressed words and endings are dropped, added or changed: fillers (अ, हुम), verb endings (चाहेंगे/चाहिए) and function words (है/हैं, यह/ये).

**Example 1: val 224349_0004** (WER 0.13)
- Reference: तो उस प्रकार जो है धीरे धीरे जब समय बीतते हैं तो दोस्तों ही बनने लगते हैं लेकिन अ और जो है वो उसके बाद घर से ज़्यादा जो मन है वो कौ कॉलेज में लगने लगता है
- Model output: तो उस प्रकार जो है धीरे धीरे जब समय बीते हैं तो दोस्तु ही बनने लगते हैं लेकिन और जो है वो उसके बाद घर से ज्यादा जो मन है वो कॉलेज में लगने लगता है
- Errors: [बीतते → बीते] [दोस्तों → दोस्तु] [अ → ∅] [ज़्यादा → ज्यादा] [कौ → ∅]
- Likely cause: fillers 'अ' and 'कौ' skipped, and endings changed (बीतते→बीते, दोस्तों→दोस्तु).

**Example 2: val 96636_0037** (WER 0.33)
- Reference: क्या कहना चाहेंगे
- Model output: क्या कहना चाहिए
- Errors: [चाहेंगे → चाहिए]
- Likely cause: verb form चाहेंगे written as चाहिए: very close in sound, different ending.

**Example 3: val 137928_0052** (WER 0.37)
- Reference: आप भी थोड़ा हाइपर हो जाते उन चीजों को देखकर कि पता नी मैं बताऊंगा तो उन्हें क्या लगेगा कहीं मुझे डाट ना पड़े इसी वजह से आप बताना भी नहीं चाहते पर अच्छी अ ज़ब हम जब
- Model output: आप भी थोड़ा हाईपर हो जाते हैं कुछ चीजों को देख कर कि पता नहीं मैं बताऊंगा तो उन्हें क्या लगेगा कहीं मुझे डांट ना पड़े इसवजह से आप बताना भी नहीं चाहते हैं पर अच्छी अह जब हमें जब कर
- Errors: [हाइपर → हाईपर] [∅ → हैं] [उन → कुछ] [∅ → देख] [देखकर → कर] [नी → नहीं] …
- Likely cause: extra हैं inserted twice and short words swapped (उन→कुछ, नी→नहीं).

**Example 4: val 8063_0030** (WER 1.00)
- Reference: हम हम
- Model output: हम्म हम्म
- Errors: [हम हम → हम्म हम्म]
- Likely cause: the reference spells the filler 'हम', the model writes 'हम्म' (the form used elsewhere): inconsistent labels, not a model error.

**Example 5: fleurs 36** (WER 0.35)
- Reference: यह शहर देश के बाकी शहरों से अलग है क्योंकि यह किसी अफ्रीकी शहर की बजाय अरब शहर लगता है
- Model output: यों शहर देज के बाकी शहरों से अलग है क्योंकि ये किसी अफ्री की शहर की बजाए अरप शहर लगता है
- Errors: [यह → यों] [देश → देज] [यह → ये] [∅ → अफ्री] [अफ्रीकी → की] [बजाय अरब → बजाए अरप]
- Likely cause: यह→यों, यह→ये, बजाय→बजाए: short words with several acceptable forms.

### English words in Devanagari (5 of 50)

Loanwords are written with native letters that lose the shape of the English word. Josh's guideline says the Devanagari form is correct, but loanwords have no single standard spelling.

**Example 1: fleurs 63** (WER 0.12)
- Reference: लोग अब कंप्यूटर स्क्रीन पर संदेश लिखते हैं शार्पनर का उपयोग करने की आवश्यकता नहीं पड़ती
- Model output: लोग अब कंप्यूटर स्क्रीन पर संदेश लिखते हैं शौकनर का उपयोग करने की आवर्षकता नहीं पड़ती
- Errors: [शार्पनर → शौकनर] [आवश्यकता → आवर्षकता]
- Likely cause: sharpener written as शौकनर; the English sound is approximated with native letters.

**Example 2: val 295513_0022** (WER 0.16)
- Reference: अ जो कलर कलर वाले मार्केट से लाइटिंग लेकल आते हैं उसको वहाँ पे लगा देते हैं हम्म कुछ भी मतलब अगर बर्थडे हो गया या किसी का एनिवर्सरी हो गया तो हम लोग क्या करते हैं कि
- Model output: जो कलर कलर वाले मार्केट से लाइटिंग लेके आते हैं उसको वहां पे लगा देते हैं हम्म कुछ भी मतलब अगर बर्दे हो गया यहा किसी का एनिवस्ट हो गया तो हम लोग क्या करते हैं कि
- Errors: [अ → ∅] [लेकल → लेके] [वहाँ → वहां] [बर्थडे → बर्दे] [या → यहा] [एनिवर्सरी → एनिवस्ट]
- Likely cause: बर्थडे→बर्दे and एनिवर्सरी→एनिवस्ट: the consonant clusters of the English word are lost.

**Example 3: val 252386_0017** (WER 0.71)
- Reference: अम आईफोन का कैमरा रियलिस्टिक है ना
- Model output: हाँ हईफोन का कैमेटा रियलेस ठीक है ना
- Errors: [अम आईफोन → हाँ हईफोन] [∅ → कैमेटा] [कैमरा रियलिस्टिक → रियलेस ठीक]
- Likely cause: आईफोन, कैमरा and रियलिस्टिक all misspelled; a filler was also written as हाँ.

**Example 4: val 252386_0008** (WER 0.50)
- Reference: गेमिंग के लिए तो बेस्ट क्योंकि जो अभी के ग्राफिक्स तो बहुत रियलिस्टिक है जी टी ए फाइव अभी लांच हुआ न बहुत सारे नए गेम हैं लेकिन जी टी ए फाइव में जो ग्राफिक्स है अभी के फोर के ग्राफिक्स है
- Model output: गेमिंग के लिए तो बेस्ट है क्योंकि जो अभी अभी के ग्राफिक्स तो बहुत रियालिस्टी का जी डी एफ आई अब यह आंच वा ना जो गए बहुत सर है नए गेम से लेकिन जी डी एफ आई में जो ग्राफिक्स है अभी के वो फोर के ग्राफिक्स है
- Errors: [∅ → है] [∅ → अभी] [रियलिस्टिक है → रियालिस्टी का] [∅ → डी एफ आई] [टी ए फाइव अभी लांच हुआ न → अब यह आंच वा ना जो गए] [∅ → सर] …
- Likely cause: the acronym 'जी टी ए फाइव' is spoken letter by letter; the model heard other letters (जी डी एफ आई).

**Example 5: fleurs 267** (WER 0.50)
- Reference: ms बीमारी केंद्रीय तंत्रिका तंत्र पर असर करती है जिसमें दिमाग स्पाइनल कॉर्ड और ऑप्टिक नर्व शामिल हैं
- Model output: एमेज बेमारी केंद्रियद तंत्र का तंत्र पर असर करती है जिसमें दिमाक स्पाइनल कॉड और ऑप्तिक नर्व शामिल है
- Errors: [∅ → एमेज] [ms बीमारी केंद्रीय तंत्रिका → बेमारी केंद्रियद तंत्र का] [दिमाग → दिमाक] [कॉर्ड → कॉड] [ऑप्टिक → ऑप्तिक] [हैं → है]
- Likely cause: ऑप्टिक and कॉर्ड misspelled; the reference itself has Latin letters 'ms', which the model cannot match.

### Words split or joined (4 of 50)

The model and the reference disagree about spaces, so one wrong boundary becomes two or three counted errors even when the letters are close.

**Example 1: fleurs 170** (WER 0.42)
- Reference: इंटरनेट लोगों और अंतर परस्पर संचार दोनों के तत्वों को मिलाता है
- Model output: इंटर नेट लोगों और अंतर परस पर संचार दोनों के ततों को मिलाता है
- Errors: [∅ → इंटर] [इंटरनेट → नेट] [∅ → परस] [परस्पर → पर] [तत्वों → ततों]
- Likely cause: इंटरनेट written as 'इंटर नेट' and परस्पर as 'परस पर'.

**Example 2: fleurs 259** (WER 0.47)
- Reference: मोसासौरस अपने समय का सबसे बड़ा शिकारी था इसलिए उसे अन्य मोसासौरस के अलावा किसी का भय नहीं था
- Model output: मोसा सोरस अपने समाई का सबसे बड़ा शिखारी था इसलिए उससे अन्या मोसा सोरस के अलावा किसी का भए नहीं था
- Errors: [∅ → मोसा] [मोसासौरस → सोरस] [समय → समाई] [शिकारी → शिखारी] [∅ → उससे] [उसे अन्य मोसासौरस → अन्या मोसा सोरस] …
- Likely cause: मोसासौरस written as 'मोसा सोरस' twice.

**Example 3: val 213211_0028** (WER 0.51)
- Reference: ऑटो को या ऑटो ले ले सकते हैं आज के मेट्रो की सुविधाएं हैं बोहोत सारी सुविधाएं हैं तो हम लोग जा सकते हैं पर ऐसे घबरा के कि ट्रेन या बस छूट जाएं तो मैं नहीं जा पाऊंगी गुस्सा करूँगी
- Model output: ऑटों को या ऑटों ले ले सकते हैं आजके मेट्रो की सुभीदाएं है बहुत सारी सुभीदाएं है तो हम लोग जा सकते हैं पर ऐसा घबराकर की ट्रेन या बहुत छूट जाए तो मैंने जापाऊंगे गुसा करूँगे
- Errors: [ऑटो → ऑटों] [ऑटो → ऑटों] [आज → आजके] [के → ∅] [सुविधाएं हैं बोहोत → सुभीदाएं है बहुत] [सुविधाएं हैं → सुभीदाएं है] …
- Likely cause: words joined (आज के→आजके, घबरा के→घबराकर, जा पाऊंगी→जापाऊंगे).

**Example 4: fleurs 106** (WER 0.57)
- Reference: आप गोमा के आस पास घूमने के लिए बोडा बोडा मोटरसाइकिल टैक्सी ले सकते हैं छोटी सैर के लिए आम तौर पर स्थानीय किराया करीब 500 कांगोलीज़ फ़्रैंक लगता है
- Model output: आप गोमा के आसपास घूमने के लिए बोड़ा बोड़ा मोटर साइकिल टेक्सी ले सकते हैं जोटी सहर के लिए आमत्वर्पल स्थानिया किराया करिफ पांसो कांगलोलीच प्रेंक लगता है
- Errors: [आस → आसपास] [पास → ∅] [∅ → बोड़ा] [बोडा बोडा मोटरसाइकिल टैक्सी → बोड़ा मोटर साइकिल टेक्सी] [छोटी सैर → जोटी सहर] [आम तौर → आमत्वर्पल स्थानिया] …
- Likely cause: mixed: आस पास joined, मोटरसाइकिल split, and other words garbled.

### Reference or clip problem (3 of 50)

The error is in the data, not the model. Seen in 10 of the 50 sampled rows (20%), counting every row where a reference problem is noted, not only the 3 in this category.

**Example 1: val 213211_0003** (WER 0.20)
- Reference: एक मिनट बस लेट हो गई थी और ट्रेन चगी गई तो मैं काफी निरास हुई बहुत गुस्सा भी आया अफसोस भी हुआ पर मैं
- Model output: एक मिनट बस लेट हो गई थी और ट्रेन्स चल गए तो मैं काफी निराज हुई बहुत गुस्सा भी आया अबसोस भी हुआ पर मैं
- Errors: [ट्रेन चगी गई → ट्रेन्स चल गए] [निरास → निराज] [अफसोस → अबसोस]
- Likely cause: 'चगी' and 'निरास' look like typos in the reference; the model wrote चल and निराज.

**Example 2: val 137928_0047** (WER 0.25)
- Reference: तो आप अपने कुश
- Model output: तो आप अपने कुछ
- Errors: [कुश → कुछ]
- Likely cause: the clip is cut mid-word, so the reference word is incomplete.

**Example 3: val 213211_0010** (WER 0.26)
- Reference: हां हुम कभी कभी तो बस इतनी भीड़ हो जाती थी या इतनी लेट हो जाती थी कभी कभी तो दौड़ के जाना पड़ता था मुझे तो
- Model output: हां कभी कभी तो बस तो मतलब कि इतनी भीर हो जाती थी या इतनी लेट हो जाती थी कभी कभी तो दौर बादौर के जाना पड़ता था मुझे तो
- Errors: [हुम → ∅] [∅ → तो मतलब कि] [भीड़ → भीर] [∅ → दौर] [दौड़ → बादौर]
- Likely cause: the words 'तो मतलब कि' were spoken but are missing from the reference, so a correct model output is counted as an insertion error.

### Numbers written as words (2 of 50 in the sample; 65 of 418 FLEURS utterances on the full test set)

FLEURS references write numbers as digits; the model writes number words. Examples 1 and 2 are from the sample, 3 to 5 from the full pool (every Nth rule over utterances where a digit token is wrong, seed 42).

**Example 1: fleurs 39** (WER 0.40)
- Reference: 29 वर्षीय डॉ मलार बालासुब्रमण्यम सिनसिनाटी के उत्तर में लगभग 15 मील की दूरी पर एक उपनगर ब्लू ऐश ओहियो में मिले जो एक टी शर्ट और अंडरवियर में सड़क के किनारे बहुत अधिक नशे की हालत में जमीन पर पड़े थे
- Model output: उन्नतिस वर्षिया डॉक्टर मलाल बाला सुब्रमानियम सेंसिनाटी के उतर में लगभक पंद्रामील की दूरी पर एक उपनहगर ब्लू एश ओहियों में मिले जो एक टीशर्ट और अंडर्यर में सड़क के किनारे बहुत अधिक नशे की हालत में जमीन पर पड़े थे
- Errors: [∅ → उन्नतिस] [29 वर्षीय डॉ मलार बालासुब्रमण्यम सिनसिनाटी → वर्षिया डॉक्टर मलाल बाला सुब्रमानियम सेंसिनाटी] [उत्तर → उतर] [लगभग 15 → लगभक पंद्रामील] [मील → ∅] [उपनगर → उपनहगर] …
- Likely cause: digits in the reference (29, 15), number words from the model (उन्नतिस, पंद्रा).

**Example 2: fleurs 279** (WER 0.52)
- Reference: रात के समय 150 और 200 के बीच प्रतियों बनती है जिन्हे अब डनलप ब्रॉडसाइड्स के रूप में जाना जाता है
- Model output: राप के समय एक सौ पचास और दोसों के बीच प्रतियों बनती है जिने अब दन लप ब्रोट साइट्स के रूप में माना जाता है
- Errors: [रात → राप] [∅ → एक सौ] [150 → पचास] [200 → दोसों] [जिन्हे → जिने] [∅ → दन लप] …
- Likely cause: 150 and 200 written as words (एक सौ पचास, दोसों); one reference token becomes several output words, so the error count grows.

**Example 3: fleurs 281** (WER 0.75)
- Reference: 11 35 बजे अग्नि बचाव दल ने अंततः आग बुझा दी थी
- Model output: ग्यारा प्यातालीस बजे अगने बचावदल ने अंतता आप बुजा दे थी
- Errors: [11 35 → ग्यारा प्यातालीस] [अग्नि बचाव → अगने बचावदल] [दल → ∅] [अंततः आग बुझा दी → अंतता आप बुजा दे]
- Likely cause: time '11 35' in the reference, 'ग्यारा प्यातालीस' from the model. The number words are misspelled (ग्यारा for ग्यारह), and 'प्यातालीस' sounds like पैंतालीस (45), not पैंतीस (35), so the number itself may be wrong too (please check by ear).

**Example 4: fleurs 219** (WER 0.53)
- Reference: हालांकि टुबर्क्युलोसिस वाले लोगों के पूरे समूह में एक्सडीआर टीबी का प्रतिशत अभी भी कम है दक्षिण अफ़्रीका में किसी भी विशेष समय पर कुल 330 000 लोगों में से 6 000 संक्रमित हैं
- Model output: हलांकि टॉर्ब्क्योलेसिस वाले लोगों के पूरे समुमें एक्स डी र टी वी का प्रत्सत अभी भी कम है दक्षड अफरिका में किसी भी विषेस समय पर कुल तीन लाक तीस हाजार लोगों में से छै हजार संक्रमित हैं
- Errors: [हालांकि टुबर्क्युलोसिस → हलांकि टॉर्ब्क्योलेसिस] [∅ → समुमें एक्स] [समूह में एक्सडीआर टीबी → डी र टी वी] [प्रतिशत → प्रत्सत] [दक्षिण अफ़्रीका → दक्षड अफरिका] [विशेष → विषेस] …
- Likely cause: '330 000' and '6 000' (space as thousands separator) became words, and the model's number is also wrong (तीस हाजार instead of 330 thousand). Conversion alone will not fix this one.

**Example 5: fleurs 381** (WER 0.50)
- Reference: वाहन को उसी दिन तकरीबन 1200 gmt के समय पर दुर्घटनास्थल से दूर ले जाया गया
- Model output: वाहन को उसी दिन तक रही बन बारा सो जीम्टी के समय पर दुरगटना स्थल से दूर ले जाया गया
- Errors: [∅ → तक रही बन] [तकरीबन 1200 gmt → बारा सो जीम्टी] [∅ → दुरगटना] [दुर्घटनास्थल → स्थल]
- Likely cause: '1200 gmt': digits and Latin letters in the reference, Devanagari words from the model.

### Repetition loops (1 of 50 in the sample; 5 on the full pools)

The decoder gets stuck repeating one token. All five real loops are listed (no sampling). Outputs are cut for length.

**Example 1: val 213211_0033**
- Reference: हम्म हम्म हाँ मैंने समझा आपक कोई भी ऐसा कुछ इन्सी ऐसा है हुआ है अनुभव जब आप ट्रेन या बस छूट जाए आपको ले … (37 words in total)
- Model output: हम्म हम्म हम्म हम्म हम्म हम्म हम्म हम्म हम्म हम्म हम्म हम्म हम्म हम्म … (108 words in total)
- Likely cause: हम्म repeated about 70 extra times after an opening 'हम्म हम्म'; the real speech after it was never written.

**Example 2: val 96636_0055**
- Reference: जी जी जी मतलब यह बहुत अच्छा फीचर है जी जी जी जी जी जी जी जी जी जिसे सर नेक्स्ट नेक्स्ट पॉइंट है हमारा … (28 words in total)
- Model output: जी जी जी मतलब ये बहुत अच्छा फीचर है जी जी जी जी जी … (143 words in total)
- Likely cause: जी repeated 136 times, after an opening 'जी जी जी'.

**Example 3: val 96636_0036**
- Reference: जी जी जी जी जैसे कि एक और पॉइंट है यह बात करना कि तकनिकी साधन जिंदगी को कैसे आसान कैसे बनाते हैं मतलब आज … (44 words in total)
- Model output: जी जी जी जी जी जी जी जी जी जी जी जी जी जी … (147 words in total)
- Likely cause: जी repeated 146 times, after an opening 'जी जी जी जी'.

**Example 4: val 213211_0025**
- Reference: घबरा के के चिल्लाना या गुस्सा करना चाहिए क्योंकि उससे कुछ नहीं होने वाला आप सांति से अगर दुसरा रास्ता ढूंढेंगे तो मतलब कुछ कर … (33 words in total)
- Model output: घब घब घब घब घब घब घब घब घब घब घब घब घब घब … (110 words in total)
- Likely cause: 'घब' repeated 110 times (the reference starts 'घबरा के के…').

**Example 5: fleurs 316**
- Reference: तथा क्रांति के बाद व्यवसाय सभी पुरुष आवेदकों के लिए खुले थे जिसमें सबसे महत्त्वाकांक्षी और सफल होने वाले सफल हो सकते थे
- Model output: था था पालते के बार्दियों सर जी पूरी पारे दो पर दो पर दो … (144 words in total)
- Likely cause: 'पर' repeated 73 times inside 'दो पर दो पर…' after a garbled start.

## 3. What the full pools add

**Numbers (notebook 09).** 65 of 418 FLEURS utterances (15.6%) have a digit in the reference. They have WER 0.4508 against 0.3564 for the rest and account for 20.0% of all FLEURS errors. Of 110 digit tokens in the references, 109 are wrong, and in all 82 wrong spans the model wrote no digit at all. Our validation references contain no digits (0 of 618) and the training labels have them in only 8 segments, so the model learned to write numbers as words. This is a convention mismatch between the training labels and FLEURS rather than mishearing.

**Repetition loops.** The fine-tuned model has 5 real loops: 1 of 418 on FLEURS and 4 of 618 on validation (the pretrained model had 93 of 618 by the same length rule). The four validation loops add at least 366 extra words, at least 7% of all 4,865 validation errors; the FLEURS loop adds at least 121 extra words, about 0.012 WER on its own (my arithmetic from word counts, not a separate measurement). Three of the four validation loops start in a clip that opens with repeated backchannels ('जी जी जी…', 'हम्म हम्म…'); that is a hypothesis from four cases. The length rule misses one of them (213211_0033, long reference), and 10 other flagged clips are real repeated backchannels or small insertions, not loops.

**Reference problems.** 10 of the 50 sampled rows (20%) have a problem in the reference: typos, words spoken but left out, a clip cut mid-word, Latin letters, or non-standard spellings. In at least three rows the model's output was correct where the reference was wrong. Single-reference WER therefore overstates the model's errors, which is the point of Q4.

## 4. Q1f: top three error types and proposed fixes

Ranking: by sample count the top three are Spelling (19), Words not recovered (10) and Small words (6). I replaced Small words with Numbers because the full test set shows numbers affect 15.6% of FLEURS utterances, which the 50-row sample under-counts (2 of 50). This is a judgement call; Small words stays as the next candidate.

| Error type | Proposed fix | How to test it | Why more data alone is not enough |
|---|---|---|---|
| Spelling (19 of 50) | (a) Normalise equivalent spellings (nukta, chandrabindu/anusvara) in scoring and in training labels. (b) Snap out-of-lexicon output words to the nearest valid word using a phonetic-class edit distance (क्ष≈च्छ, भ≈ब, ढ़≈र), with the lexicon taken from the words Q3 classifies as correctly spelled, and only below a distance threshold. | (a) WER before/after on the spelling rows that are valid variants, and on the repeated errors हाँ→हां, ज़रूरी→जरूरी, ज़्यादा→ज्यादा. (b) Tune the threshold on validation (never FLEURS); measure on the sampled spelling rows and check that the other rows do not get worse. | The training labels themselves are inconsistent (हाँ / हा / हां, ज़्यादा / ज्यादा), so more of the same labels adds more inconsistency. Needs canonical spellings. |
| Words not recovered (10 of 50) | Bias towards real words: (a) test beam search (5 beams) against greedy for both models; (b) pass rare terms through Whisper's text prompt; (c) rescore the n-best list with a Hindi n-gram language model built from the training text plus a public Hindi corpus. Flag low-confidence outputs (average token log-probability) for human re-transcription, which is the goal of Josh's Q3. | FLEURS WER with and without each step, same settings for both models; list of the 10 sampled rows to see which ones change. | Rare words and names are rare in any 10 hours of audio. The knowledge has to come from text, not from more of the same recordings. |
| Numbers (15.6% of FLEURS utterances) | Rule-based number-words-to-digits converter: table for 0 to 99 (Hindi numbers are irregular), multipliers सौ / हज़ार / लाख / करोड़, year pattern ('उन्नीस सौ पचास'), an exception list for idioms ('दो-चार बातें', 'एक' as an article), and fuzzy matching of misspelled number words (ग्यारा→ग्यारह). Score with spaces inside digit groups removed ('330 000' → '330000'). | The 65 FLEURS utterances with digits, before and after; the other 353 as a side-effect check; validation unchanged, because its references use words. | The training labels use words, so more of the same labels teaches the model to keep writing words. |

One more cheap fix, for the loops: cut repeats back to the longest repeat seen in the training references (implemented and measured in section 5).

## 5. Q1g: fix implemented and measured: Hindi number words to digits

Code: `scripts/hindi_numbers.py` (it is also the Q2a converter). Evaluation: `notebooks/10_number_fix.ipynb`, run on the 418 FLEURS predictions of the fine-tuned model. Rules written down in the code: two small numbers in a row ('दो चार बातें') stay as words, a lone 'एक' stays, repeated numbers ('दो दो') stay, 'अरब' and 'तेरा' are not numbers, 'सो' counts as 'सौ' only right after a number.

Fixed before looking at results: **version A** = convert all numbers, exact spellings only (what Josh's Q2a asks for). Variations reported next to it: **B** = only numbers of 10 or more, **C** and **D** = A and B with fuzzy matching of misspelt number words. References were also tidied for scoring ('330 000' becomes '330000'). Targeted subset: the 65 FLEURS utterances with a digit in the reference; side-effect check: the other 353.

| Version (converter + reference tidying) | 65 digit utterances | 353 other | All 418 |
|---|---|---|---|
| Before (nothing changed) | 0.4508 | 0.3564 | 0.3720 |
| Reference tidying only | 0.4537 | 0.3564 | 0.3724 |
| **A: all numbers** | **0.4302** | 0.3593 | 0.3710 |
| B: only numbers >= 10 | 0.4319 | 0.3568 | 0.3691 |
| C: A + fuzzy | 0.4290 | 0.3593 | 0.3708 |
| D: B + fuzzy | 0.4308 | 0.3568 | 0.3690 |

The five examples from section 2 (version A, WER before to after): fleurs 39: 0.40 to 0.38; fleurs 279: 0.52 to 0.38; fleurs 281: 0.75 to 0.67; fleurs 219: 0.53 to 0.47; fleurs 381: 0.50 to 0.38.

**What this shows**
- On the targeted subset the fix helps: WER 0.4508 to 0.4302 with version A (about 0.02 lower). Over the whole test set it is small: 0.3720 to 0.3710 (A) or 0.3691 (B), about 0.003 at best. My earlier guess of 0.01 or more was too high.
- Small numbers are the problem for version A. FLEURS references write 100 and up as digits every time (40 digit tokens, 0 words) and 10 to 99 mostly as digits (37 against 11), but 1 to 9 about half and half (23 digits, 27 words). Converting every number therefore turns words the reference keeps into digits: of the changes version A made in utterances with no digit in the reference, 25 hit a word the reference keeps (mostly 'दो'), and WER on those 353 rose from 0.3564 to 0.3593. Version B avoids most of that (0.3568).
- Only a small part of the digit tokens is recovered: version A made 29 conversions that match a digit in the reference, against 110 digit tokens in the references. The rest are not converted or are wrong because the model's number words are misspelt or merged (fleurs 279 'दोसों', fleurs 39 'पंद्रामील', fleurs 219 'लाक' for 'लाख', fleurs 281 'प्यातालीस'), or the number itself is wrong.
- Fuzzy matching adds almost nothing (about 0.001) and does not hurt.
- Version B is the better setting on this test set. I chose it after seeing the table and the reference-style counts, so it is a post-hoc choice, and the A-versus-B gap on all 418 utterances (0.002) is small.

Before/after examples (version A, converted spans only):
- fleurs 279: 'एक सौ पचास' becomes 150 (reference 150). Not fixed: 'दोसों' for 200.
- fleurs 381: 'बारा सो' becomes 1200 (reference 1200). Not fixed: 'जीम्टी' against Latin 'gmt'.
- fleurs 281: 'ग्यारा' becomes 11. Not fixed: 'प्यातालीस'.
- fleurs 39: 'उन्नतिस' becomes 29 (reference 29).
- fleurs 219: 'छै हजार' becomes 6000 (matches the reference). 'तीन लाक तीस हाजार' becomes '3 लाक 30000', which is wrong (reference 330000), because 'लाक' is not recognised.

### Second fix: loop guard (notebook 11)

Code: `scripts/loop_guard.py`. The rule was fixed before looking at results: for repeat units of 1 to 4 words, take the longest repeat found in the **training** references (measured: {1: 8, 2: 5, 3: 3, 4: 2}) and cut any longer repeat in the model output back to that length. FLEURS and validation were not used to set it.

| Set | Subset | Utterances | WER before | WER after |
|---|---|---|---|---|
| FLEURS | all | 418 | 0.3720 | **0.3613** |
| FLEURS | the real loop | 1 | 6.2174 | 1.3913 |
| FLEURS | everything else | 417 | 0.3590 | 0.3590 |
| Validation | all | 618 | 0.3823 | **0.3530** |
| Validation | the real loops | 4 | 3.4155 | 0.8451 |
| Validation | everything else | 614 | 0.3481 | 0.3474 |

- The guard changed 7 utterances: the 5 real loops, plus two where the model wrote far more 'जी' than the reference (96636_0053: 13 words against 8, WER 0.75 to 0.13; 96636_0005: 11 against 7, WER 0.71 to 0.29). No FLEURS utterance other than the loop was touched.
- Both fixes together on FLEURS (loop guard, then number converter version B, references tidied): **0.3720 to 0.3584**. The loop guard alone is worth about 0.011, the number converter about 0.003.
- The loop utterances are still far from right after the guard (WER 0.85 to 1.39), because the real speech after the loop was never written. The guard limits the damage; it does not recover the words.
- The loops were found on these same test sets, and the limits come from the training references only. There is no separate held-out set to confirm the gain.

## 6. Caveats

- 50 rows is a small sample; category counts are rough, and each row has one primary label although many contain several error types.
- Several 'likely cause' lines are my reading of the text. Where I did not listen to the audio, the cause is a hypothesis.
- FLEURS has several recordings of the same sentence by different speakers, so sampled FLEURS rows are not fully independent (rows 108 and 173 share a sentence).
- Both test sets use one fixed decoding setting (greedy); beam search has not been tested yet.
