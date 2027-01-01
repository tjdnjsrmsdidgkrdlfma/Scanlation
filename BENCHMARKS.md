# 벤치마크 종합 — detector · recognizer · translator

흩어진 측정 문서들의 **결론만** 파이프라인 순서로 모은 색인이다. 수치의 경위·반증·재현 커맨드는 각 절이 가리키는 **1차 자료**에 있고, 여기서 반복하지 않는다. 어떤 레버를 이미 재봤는지, 무엇이 채택·기각됐는지를 한 곳에서 확인하는 용도다.

## 지금의 파이프라인 (기준선)

배포한 유닛으로 네 컷 만화와 색이 있는 게임 만화를 한 쪽씩 보내 쟀다(2027-01-01, MI50 전력 캡 100W). 앞 엔진은 같은 날 같은 쪽으로 쟀다.

| 스테이지 | 엔진 | 디바이스 | 한 쪽 평균 | 비중 | 앞 엔진 |
|---|---|---|--:|--:|---|
| **detect** | comic-text-and-bubble-detector v4-s (ONNX Runtime) | CPU | 0.06초 | 1% | 앞 판 0.25초 |
| **recognize** | PaddleOCR-VL-1.8-manga-yomiframe-v2 (llama.cpp/Vulkan) | 9060 XT | 0.99초 | 16% | PaddleOCR-VL-For-Manga 1.20초 |
| **translate** | gemma-4-26b-a4b-manga-translate + 쪽 그림 (llama.cpp/Vulkan) | MI50 | 5.10초(중앙값 4.90) | 83% | gemma-4-26B-A4B 3.14초(중앙값 3.34) |

recognize는 28쪽 291조각, translate는 그 가운데 9쪽이다.

- 이어서 번역하면: 48쪽에 281초(쪽당 5.8초), 앞 번역기는 171초(3.6초). 둘 다 두 쪽씩 보냈고, 84°C부터 전력을 60W로 낮추며 쟀다.
- 앱에 처음 보는 11쪽을 여섯 쪽씩 겹쳐 보내면 40.6초에 모두 끝난다(쪽당 3.7초, 번역은 두 쪽씩). 인식기가 내려가 있을 때의 첫 쪽은 8.9초다.
- 이 절의 translate 시간은 초안 모델, 그림 미리 읽기, 9060 XT에 둔 비전 인코더, 기다리는 쪽의 그림을 미리 바꾸기 없이 잰 것이다. 운영에는 넷 다 들어 있다. 초안 모델은 다른 여덟 쪽에서 번역 한 쪽을 5.55초에서 4.97초로, 미리 읽기는 그 위에서 검출부터 번역까지를 네 컷 쪽 4.71 → 3.94초, 큰 쪽 8.91 → 8.20초로 줄인다. 비전 인코더를 옮기면 네 컷 여섯 쪽을 한꺼번에 보낼 때 21.6 → 18.5초다([translate-quality.md](packages/scanlation-server/tools/translate-quality.md)의 「초안 모델을 붙인다」부터 네 절). 단계가 겹쳐 도는 모습은 [pipeline-timeline.html](packages/scanlation-server/tools/pipeline-timeline.html)에 있다.
- 큰 쪽은 그림과 원문을 읽는 데만 3초 안팎이 든다. 네 컷 쪽(420×1200)은 1.5초다.

**다음 레버는 translate(83%)다.** 나머지 둘을 모두 없애도 한 쪽에 5초가 남는다.

### 앞 구성 (2026-07-26)

같은 21장 챕터를 [run_report.py](packages/scanlation-server/tools/run_report.py) serial로 돌린 값. **양 llama-server 재시작 직후**(프롬프트 캐시 없음), recognizer 옵션 `box` / 300k, MI50 전력 캡 150W. 출처 [recognize-decode-bound.md §8](packages/scanlation-server/tools/recognize-decode-bound.md). 쪽도 전력 캡도 달라 위 표와 나란히 놓지 않는다.

| 스테이지 | 엔진 | 디바이스 | 중앙값 | 비중 |
|---|---|---|---|---|
| decode | — | CPU | 11.9ms | 0.6% |
| **detect** | comic-text-and-bubble-detector (RT-DETR-v2) | CPU | 302.1ms | 14.4% |
| **recognize** | PaddleOCR-VL-For-Manga (llama.cpp/Vulkan) | 9060 XT | 502.8ms | 23.9% |
| **translate** | gemma-4-26B-A4B (llama.cpp/Vulkan) | MI50 | 1293.8ms | 61.6% |
| 페이지 total | | | **2101.6ms** | serial 0.43 p/s · 동시성 2에서 21장 32.8초 |

> 재확인 (2026-07-26): recognize를 socket activation으로 온디맨드화한 뒤 같은 구성으로 5페이지 serial — **0.437 p/s**(위 0.43과 일치), detect ~295 / recognize 377~682 / translate 958~1392ms. 유휴 후 첫 페이지만 콜드스타트(detect 3072 · recognize 2690ms)를 낸다.

lockwait / semwait 모두 0 — 서버 측 직렬화는 남아 있지 않다.

## 문서 지도

| 문서 | 역할 | 다루는 것 | 상태 |
|---|---|---|---|
| [detect-runtime.md](packages/scanlation-server/tools/detect-runtime.md) | detector | 앞 판의 CPU 레버·ONNX Runtime·GPU detect, 9060 XT hang 분석 | 종결 |
| [recognize-cpu-threads.md](packages/scanlation-server/tools/recognize-cpu-threads.md) | recognizer | manga-ocr CPU 스레드/워커 배치 | 종결 |
| [recognize-crop-batching.md](packages/scanlation-server/tools/recognize-crop-batching.md) | recognizer | crop 배치(단일 forward에 N크롭) | 종결(기각) |
| [recognize-gpu-speed.md](packages/scanlation-server/tools/recognize-gpu-speed.md) | recognizer | flash · 해상도 캡 · 멀티워커(W·K) | 종결 |
| [recognize-decode-bound.md](packages/scanlation-server/tools/recognize-decode-bound.md) | recognizer | decode 병목 규명 → llama.cpp 교체 | 현행 기준 |
| [translate-gpu-mi50.md](packages/scanlation-server/tools/translate-gpu-mi50.md) | translator | MI50 도입·폭주·동시성·서버 설정 | 현행 기준 |
| [translate-gpu-mi50-rocm.md](packages/scanlation-server/tools/translate-gpu-mi50-rocm.md) | translator | gfx906 ROCm 재도전 경로 | 종결(된다·동률) |
| [translate-ollama-gfx906.md](packages/scanlation-server/tools/translate-ollama-gfx906.md) | translator | ollama를 gfx906에 올려보고 되돌린 기록 + recognize socket activation | 종결(기각) |
| [cooling-mi50-fans.md](packages/scanlation-server/tools/cooling-mi50-fans.md) | translator(인프라) | 팬·쉬라우드·fancontrol | 하드웨어 대기 |
| `compare_out/`(로컬) | detector · recognizer | 모델 대결 원본 출력 | gitignore, 개발 PC에만 |

detector의 **런타임·속도**는 [detect-runtime.md](packages/scanlation-server/tools/detect-runtime.md)에 있지만, **모델 대결(정확도) 쪽은 커밋된 1차 자료가 없다** — 산출물이 [.gitignore](.gitignore)된 `packages/scanlation-server/compare_out/`(`_compare.md`, `_compare_box.html`, `_compare_crops.md`)에 있어서다. 그래서 아래 detector 절의 모델 선정·튜닝 부분과 recognizer 정확도 표는 **이 문서가 그 결론의 유일한 커밋본**이다.

---

# 1. detector — comic-text-and-bubble-detector

## 결론

| 항목 | 값 |
|---|---|
| 채택 모델 | **`ogkalu/comic-text-and-bubble-detector`**의 v4-s(`detector-v4-s_int8.onnx`, 11MB). 기본값은 [config.py](packages/scanlation-server/app/config.py)의 `default_detector` |
| 이긴 상대 | comic-text-detector(구 기본), kiuyha YOLO26, ogkalu yolov8m, kitsumed seg |
| 확정 튜닝 | `conf=0.25`, `nms_iou=0.6`, `contain_thresh=0.85`, 클래스 `text_bubble`+`text_free` |
| 후처리 | IoU + **IoS**(intersection-over-smaller) dedup — NMS-free 모델인데도 중첩·내포 박스를 낸다 |
| 대가 | **축 정렬 박스만** — 회전 quad를 주던 comic-text-detector의 이점을 포기했다 |
| 런타임 | ONNX Runtime, CPU. torch·transformers를 쓰지 않는다 |
| 현재 비용 | 60ms/페이지 = 파이프라인의 **1%** |

## 대결 방법

모델 대결은 앞 판(RT-DETR-v2)으로 했다. [compare_models.py](packages/scanlation-server/tools/compare_models.py)(연구용 하네스)로 같은 만화 페이지에 여러 HF 검출기를 돌려 `compare_out/<분류>/<이미지>/<모델>.png`로 비교했다. 표본은 **17페이지를 5분류**(노이즈 / 많은 글씨 / 말풍선X / 손글씨 / 평범)로 나눈 것이고, 같은 표본이 아래 recognizer 대결의 크롭 공급원이기도 하다(106 크롭).

**모델별 성격**(눈으로 판정):

- **comic-text-and-bubble-detector** — 텍스트 커버리지 최상, 클래스 인지, GPU에서 빠름. 축 정렬 박스.
- **comic-text-detector** — 텍스트를 다 잡고 회전 quad를 주지만, 노이즈를 과검출하고 인접 영역을 합쳐 버리며 가려진 글자에서 실패.
- **kiuyha YOLO26** — 말풍선이 깨끗할 때만 좋고, 아니면 0 박스.
- **ogkalu yolov8m** — 결함은 없으나 평범.
- **kitsumed seg** — 말풍선 전용이지만 말풍선만큼은 탁월 → **하이브리드 후보**(마스크/인페인트는 kitsumed, 텍스트는 RT-DETR).

## 튜닝에서 확정된 것

- **클래스 필터가 먼저다.** 컨테이너인 `bubble` 박스가 내부 텍스트와 겹쳐 중복처럼 보였다 — 텍스트 클래스만 남긴다.
- **conf는 판마다 다르다.** 앞 판은 0.6이어야 저신뢰 노이즈가 걸러졌고, v4-s는 0.25다(아래 「새 후보와 견준 것」).
- **conf로 못 잡는 잔여물이 있다.** 고신뢰 노이즈(예: 노이즈/133914778)는 어떤 conf에서도 살아남는다 — 필요한 건 conf가 아니라 **크기 하한**이다. `min_area`·`min_side`로 구현돼 `/admin`에 있고(env `SCANLATION_DETECT_MIN_AREA`/`_MIN_SIDE`), **기본은 0 = 끔**이다. 켤 값은 실사용 박스 분포를 보고 정한다 — 아직 안 정했다.

## 새 후보와 견준 것 (2027-01-01)

네 컷 만화 20쪽과 팬 만화 7쪽에 네모를 그려 Claude(Opus 5.6)가 눈으로 셌고, 색이 있는 공식 게임 만화 28쪽을 더했다. 손글씨와 거친 톤은 아래 표에서 따로 본다. 시간은 CPU 4스레드 단독의 쪽당 중앙값이다.

| 모델 | 놓친 말풍선 대사 | 말풍선 밖 작은 글 26개 가운데 | 시간 |
|---|---|---|---|
| 앞 판(RT-DETR-v2), `conf=0.6` | 0 | 6 | 385ms |
| 앞 판, `conf=0.4` | 0 | 약 13 | 같다 |
| **v4-s**(`detector-v4-s_int8.onnx`), `conf=0.4` | 1(팬 만화) | 17 | **66ms** |
| `lordtrilink/manga-text-detector-v0` | 게임 만화에서 24 | 17 | — |
| `mayocream/comic-layout-yolo26s` | 게임 만화에서 44 | — | — |
| `tori29umai/rtdetrv4-x-manga109s_v4` | 말풍선 밖 글 15 | — | 약 6초 |
| `koharu-layout-highres` ONNX | — | — | 15초 초과 |

- 이 자료에서는 앞 판의 `conf=0.4`와 v4-s 모두 글이 아닌 것을 잡지 않았다.

**손글씨와 거친 원고까지 넣으면 v4-s를 `conf=0.25`로 쓰는 것이 가장 낫다.** 전체 이용가 팬 만화에서 손글씨 14쪽과, 평평한 곳의 거칠기를 재어 고른 톤·노이즈 16쪽을 더했다. 78쪽에서 어느 설정이든 상자를 그렸고 인식기(YomiFrame v2)가 글자를 읽어 낸 자리를 모두 모으고, 설정마다 그 가운데 몇 곳을 찾는지 셌다. 모든 설정이 함께 놓친 글은 세지 못한다.

| 설정 | 손글씨·노이즈 30쪽 (271곳) | 네 컷 20쪽 (281곳) | 게임 28쪽 (227곳) | 합계 779곳 | 앞 판 `0.6`이 찾는 것 가운데 잃는 곳 |
|---|--:|--:|--:|--:|--:|
| 앞 판 `conf=0.6` | 215 | 244 | 216 | 675 | — |
| 앞 판 `conf=0.4` | 246 | 256 | 223 | 725 | 0 |
| v4-s INT8 `conf=0.4` | 232 | 264 | 219 | 715 | 7 |
| v4-s INT8 `conf=0.3` | 250 | 280 | 222 | 752 | 3 |
| **v4-s INT8 `conf=0.25`(배포)** | 256 | 280 | 222 | **758** | 3 |
| v4-s INT8 `conf=0.2` | 262 | 280 | 225 | 767 | 3 |
| v4-s 원본(FP32) `conf=0.3` | 255 | 266 | 226 | 747 | 3 |

- v4-s만 찾은 것에는 대사도 있다(`…結婚しよう`, `むかえにきたのにっ`). 나머지는 대부분 말풍선 밖 혼잣말과 효과음이다. 잃는 3곳은 효과음과, 다른 상자와 겹친 글이다.
- **0.25에서 멈추는 까닭은 헛글이다.** 0.3에서 0.25로 낮추면 상자 15개가 늘고 그 가운데 12개가 글자다. 나머지 셋은 인식기가 빈 글로 돌려주어 번역까지 가지 않는다. 0.2까지 낮추면 35개가 더 느는데, 톤이나 무늬를 `……`로 읽어 번역까지 가는 것이 여기서 나오기 시작한다.
- 0.3에서 헛상자(얼굴 그림, 빈 톤)는 78쪽에 10개이고 앞 판을 0.4로 낮추면 3개다. 모두 빈 글로 걸러진다.
- **모델 대결에 쓴 17쪽(위 「대결 방법」)에서는 얻고 잃는 것이 비슷하다.** 혼잣말·효과음·포장지 글 다섯 곳을 더 찾고, 하트에 가린 큰 글자(`かわいい`)와 이름·직업이 적힌 상태창 하나를 놓친다. 상태창은 점수가 0.17쯤이다. 말풍선 대사는 놓치지 않는다.
- 두 모델이 같은 자리에 그린 상자를 읽히면 글자까지 같은 것이 686개, 다른 것이 21개다. 다른 것은 붙은 글을 나눈 것이 많고, 끝 글자를 자른 것이 하나 있다(`…繋ぐのよ`→`…繋ぐ`).
- FP32 파일은 저장소에서 지워져 있고(커밋 `5084e7d`에만 남았다) 속도도 INT8과 같아(4스레드에서 48ms 대 52ms, 앞 판 317ms) 고를 까닭이 없다.

## 남은 레버

- **시간에는 남은 레버가 없다.** 한 쪽 60ms로 파이프라인의 1%다. 입력은 640×640 고정이라 해상도 노브도 없다.
- **앞 판(RT-DETR-v2)으로 잰 것은 [detect-runtime.md](packages/scanlation-server/tools/detect-runtime.md)에 있다** — torch CPU 237ms가 바닥이었고, 같은 모델의 ONNX는 2.33배 빨랐지만 대사를 놓쳤고, GPU는 9060 XT를 두 번 멈췄다. 그래서 detect는 CPU에 둔다. v4-s 플러그인은 GPU를 고르는 칸이 없다.
- **⚠ 9060 XT는 컴퓨트 소비자를 하나만 받는다** — 2026-08-05 하루에 GPU hang **7건**, 전부 이 카드고 MI50은 0건이다. **온도(이벤트 0건, 36~45°C)도 VRAM(2.6GB일 때도 발생)도 아니고** `ring comp timeout`에 seq 차이 1~2 — 제출한 작업 하나가 안 끝나 드라이버가 링을 리셋한다. 프로세스가 하나여도 난다. 변형 비교는 서버 2개까지. 상세는 [detect-runtime.md §5](packages/scanlation-server/tools/detect-runtime.md).
- **크기 하한 값 정하기** — 옵션(`min_area`·`min_side`)은 있고 기본 0(끔)이다. 실제 노이즈 박스의 크기 분포를 봐야 켤 값이 나온다.
- **kitsumed 하이브리드** — 말풍선 마스크가 필요해지면.

---

# 2. recognizer — PaddleOCR-VL-1.8 manga YomiFrame v2

## 결론

| 항목 | 값 |
|---|---|
| 채택 모델 | **`SkyGazerZ/PaddleOCR-VL-1.8-manga-yomiframe-v2-GGUF`** Q8_0 — 뜻이 달라지게 읽은 것이 276조각에 0개다(아래 「새 후보와 견준 것」). 비상업 허가(CC BY-NC-SA 4.0) |
| 앞 모델 | `jzhang533/PaddleOCR-VL-For-Manga` — 인간 블라인드 채점 **88%**. `/admin`에서 `llama.cpp` 인식기를 고르면 쓴다 |
| 런타임 | **llama.cpp**(GGUF, Vulkan). 앞 모델은 transformers 경로도 `/admin`에 폴백으로 남아 있다 |
| 속도 | 9060 XT에서 조각당 **101ms**, 앞 모델 115ms(28쪽·291조각, `box`/300k). 아래 변천사의 crops/sec는 앞 모델을 다른 42크롭에서 잰 값이라 이 둘과 나란히 놓지 않는다 |
| GPU 핀 | **`GGML_VK_VISIBLE_DEVICES` 필수**. `--device`로 걸면 4.4x를 잃는다 |
| 전처리 | `downscale_mode=box`, `max_pixels=300000` |
| 겹쳐 보내는 수 | **2** — `/admin` 플러그인 옵션의 인식 동시 처리 수 |
| 폴백 | manga-ocr — 74%지만 CPU 171ms/crop으로 돌아간다 |

## 정확도 — 인간 블라인드 채점 (106 크롭, 분류별 수용률 %)

같은 17페이지에서 나온 106 크롭을 통합 HTML에서 셀 클릭 투표로 채점했다(= "이 판독은 수용 가능"). 시점 2026-07-04.

| 분류 | 크롭 | manga-ocr | qwen3vl | dots_ocr | PaddleOCR-VL | **PaddleOCR-VL-For-Manga** | mit_48px_ctc | mit_48px |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 노이즈 | 15 | 93 | 60 | 13 | 53 | **93** | 60 | 80 |
| 많은 글씨 | 40 | 65 | 73 | 35 | **88** | **88** | 43 | 70 |
| 말풍선X | 17 | 82 | 53 | 6 | 59 | **88** | 18 | 35 |
| 손글씨 | 27 | 67 | 41 | 22 | 30 | **81** | 22 | 48 |
| 평범 | 7 | 86 | 57 | 71 | 71 | **100** | 86 | 100 |
| **합계** | 106 | 74 | 58 | 26 | 62 | **88** | 39 | 62 |

- **승인은 최고점이 아니라 "약한 분류가 없음"이다.** 모든 분류에서 1위 또는 공동 1위.
- **파인튜닝이 산 것**은 만화 고유의 어려움뿐이다 — 베이스 PaddleOCR-VL 대비 손글씨 **+51**, 노이즈 +40, 말풍선X +29, 평범 +29, **많은 글씨 +0**(베이스가 이미 88%).
- **manga-ocr의 약점은 많은 글씨 65%** — 숫자·영문·기호 계열이고, 어려운 크롭에서 가끔 환각한다. 거꾸로 순수 VLM(qwen3vl 등)은 기호는 잘 읽고 **일본어 본문이 약하다**(qwen 평범 57%).
- **dots_ocr는 탈락**(말풍선X 6% = 17개 중 1개), mit_48px_ctc는 전 분류에서 mit_48px에 뒤졌다.

**채점에서 빠진 엔진을 다시 돌릴 때의 함정.** 가중치와 전용 환경은 정리돼 있어 다시 받아야 한다.

- **qwen3-vl(ollama)** — 태그는 `qwen3-vl:4b-instruct`여야 한다. 기본 태그는 thinking 모델이라 `think:false`가 듣지 않고(ollama#12837) `/no_think`도 무시돼 크롭당 25~30초에 빈 출력이 섞인다. instruct는 ~0.6초/크롭이다.
- **PaddleOCR-VL 원본** — transformers 5.x 네이티브 로드(`AutoModelForImageTextToText`)만 된다. `trust_remote_code` 경로는 rope `KeyError:'default'`로 깨진다. ~2초/크롭. 파인튜닝판(PaddleOCR-VL-For-Manga)은 읽을 수 있는 processor를 싣지 않아 processor를 `PaddlePaddle/PaddleOCR-VL`에서 받는다.
- **dots.ocr** — transformers **4.51.0**이 정확히 필요하고, 모델 경로에 마침표가 있으면(`dots.ocr`) `transformers_modules`가 깨져 마침표 없는 경로(`snapshot_download`)로 받아야 한다. `repetition_penalty=1.1`, ~1583ms/크롭. LaTeX를 지어내고 손글씨에서 반복 루프에 빠진다.
- **mit_48px 계열**(zyddnys/manga-image-translator, GPL) — **줄 단위** OCR이라 줄 분리기가 줄 하나씩 먹여야 한다. 채점에 쓴 잉크 투영 분리기는 거칠었고, 말풍선X·손글씨에서 무너진 것은 모델이 아니라 이 분리기 탓일 수 있다(검출기 quad로 줄을 따 보는 대안은 채점을 다시 돌리지 못했다). 속도는 ctc 36ms/크롭, attention 1206ms/크롭. gnurt2041/MangaOCR은 학습 저장소라 공개 가중치가 없다.
- **MangaLMM**(hal-utokyo, Qwen2.5-VL-7B 기반) — 크롭이 아니라 **페이지 전체**에서 검출과 인식을 한 번에 하는 모델이라 크롭 OCR 표에 들어가지 않는다. 크롭을 먹이면 곧바로 EOS를 낸다. 4비트(nf4, 5.9GB)로 올려야 한다(bf16 ~16GB는 오프로드로 스래싱). 프롬프트는 `Please perform OCR on this image and output the recognized Japanese text along with its position (grounding).` 그대로, `min_pixels=3136`·`max_pixels=2116800`, 출력은 `{bbox_2d, text_content}` JSON 목록이고 ~17초/페이지다. 검출→크롭→OCR을 한 모델로 바꿀 후보지만 아직 채점하지 않았다.

## 새 후보와 견준 것 (2027-01-01)

네 컷 만화 글 조각 244개와 팬 만화 32개에서 **뜻이 달라지게 읽은 것**을 셌다. 모델끼리 답이 갈린 조각만 Claude(Opus 5.6)가 그림을 보고 정답을 정했으므로, 모두 똑같이 틀린 것은 빠져 있다. 위의 사람 채점과 잣대가 다르다.

| 모델 | 276조각 | 네 컷 만화 전체 1,265조각 | 조각당 | 실행 |
|---|---|---|---|---|
| **YomiFrame v2**(`SkyGazerZ/PaddleOCR-VL-1.8-manga-yomiframe-v2-GGUF`) | **0** | **1** | **250ms** | llama.cpp |
| Hayai v2.7 | 4 | — | 190ms | CPU, transformers(`trust_remote_code`) |
| CharSpot v2-base(`muscgab/manga-ocr-charspot-v2-base`) | 5 | 3 | 19ms(p90 71) | CPU, ONNX |
| PaddleOCR-VL-1.8 만화판(`mayocream/PaddleOCR-VL-1.8-manga-GGUF`) | 7 | — | — | llama.cpp |
| PaddleOCR-VL-For-Manga | 15 | 25 | 296ms | llama.cpp |

llama.cpp 줄은 배포와 같은 실행 파일로 MI50에서 잰 값이라 9060 XT의 속도가 아니다 — 9060 XT에서는 101ms 대 115ms다. YomiFrame은 `llama-quantize`로 만든 Q8_0이고, 276조각 모두 BF16과 글자까지 같다(BF16은 306ms).

- **PaddleOCR-VL-For-Manga의 15개 가운데 9개가 팬 만화 32조각에서 나왔다.** 글씨가 또렷한 공식 게임 만화 216조각에서는 셋이 거의 같다.
- **PaddleOCR-VL-For-Manga가 틀리는 글**: 손글씨(`変なとこ`→`ホズなとこ`, `机`→`れ`), 비슷한 한자(`会長`→`今長`, `牛丼`→`牛井`), 첫 글자나 첫 토막 빠짐(`次、`), 여는 따옴표 빠짐, 한자 `一`→`ー`, 읽는 순서.
- **인식만 바로잡으면 번역도 바로잡힌다.** 인식이 틀려 번역이 틀린 14줄을 다시 번역하니 13줄이 맞았다.
- YomiFrame v2는 줄바꿈 없이 한 줄로, 문장부호는 반각(`!`·`?`)으로 읽는다. 학습된 지시문은 플러그인 안에 있다. 허가는 CC BY-NC-SA 4.0(비상업)이고, 그 앞 판은 Apache-2.0이나 재지 않았다.
- 9060 XT에서 잰 네 컷·게임 만화 28쪽·291조각에서 표기 차이를 빼고 두 모델이 달리 읽은 것은 16개다. `本人当`→`本当`, `れの中`→`机の中`, `ー週間`→`一週間`처럼 대부분 바로잡은 것이고, 동그라미 셋(`○○○`)을 `CCc`로 읽은 것과 `♡`를 빠뜨린 것이 하나씩 있다.
- CharSpot은 CPU로 도는 대안이다. 긴 가로글과 숫자, 작은 가나에 약하고 플러그인을 새로 만들어야 한다.

### YomiFrame v2의 설정 값

78쪽의 676조각에서 쟀다(9060 XT, 배포한 유닛).

| 설정 | 값 | 잰 것 |
|---|---|---|
| 겹쳐 보내는 수 | **2** | 서버만 보면 1 → 7.0조각/초, **2 → 9.6**, 4 → 10.1이고 조각 하나의 시간은 107 → 186 → 306ms다. 앱을 거치면 한 쪽이 1,095 → 987ms이고 읽은 글은 291조각 모두 같다. 앞 모델은 겹쳐도 이득이 없었다(아래 「레버 판정」) |
| `max_pixels` | **300000** | 넘는 조각은 1.8%뿐이다. 그 조각에서 끔 308ms, 600k 286ms, 300k 215ms, 150k 157ms이고 달리 읽은 것은 37개에 1·2·3개다 |
| `downscale_mode` | **box** | `lanczos`와 시간도 읽은 글도 같다 |
| `max_tokens` | **256** | 실제 글은 50토큰을 넘지 않는다. `はぁあああ…`처럼 같은 글자가 이어지는 조각은 상한까지 되풀이할 때가 있다 |

## 속도 변천사 — 같은 42 크롭 기준

| # | 단계 | crops/sec | 직전 | 누적 | 출처 |
|---|---|---|---|---|---|
| 0 | CPU | ~0.017 | — | **1x** | 플러그인 docstring `~60s/crop`(어림) |
| 1 | GPU, flash OFF | 0.094 | ~5.6x | ~5.6x | [gpu-speed](packages/scanlation-server/tools/recognize-gpu-speed.md) |
| 2 | **+ AOTriton flash attention** | 0.345 | **3.7x** | ~21x | 〃 — env 한 줄 |
| 3 | + 해상도 캡 150k / `pow2` | 0.58 | 1.7x | ~35x | 〃 |
| 4 | + 멀티워커 W4·K2 | ~0.77 | 1.3x | ~46x | 〃 |
| 5 | **llama.cpp로 런타임 교체** | 1.274 | 1.7x | ~76x | [decode-bound §5](packages/scanlation-server/tools/recognize-decode-bound.md) |
| 6 | **+ GPU 핀을 env로** | **5.585** | **4.4x** | **~340x** | 〃 §6 |
| 7 | 현재 — `box` / 300k | 4.277 | 0.77x | **~260x** | 〃 §7 — 절단되던 크롭을 되사는 의도적 후퇴 |

**누적에 `~`가 붙은 이유**: 0번의 `~60s/crop`은 잰 값이 아니라 어림이라 유효숫자가 없다. 배수를 정밀하게 인용해야 하면 실측된 첫 점인 **1번을 기준으로 쓴다 — 6번 59x, 현재 46x.** 크기만 말하면 크롭 하나에 1분 → **1초에 4개**다.

**가장 큰 두 도약(2·6번)은 튜닝이 아니라 잘못된 설정을 고친 것이다.** 캡·멀티워커를 다 짜낸 3·4번의 합이 2.2배인데, 런타임 교체+핀(5·6번)이 7.3배다.

## 레버 판정

| 레버 | 판정 | 근거 |
|---|---|---|
| **AOTriton flash attention** | ✅ 채택 3.7x | `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` — sdpa가 math 폴백 대신 flash 커널을 탄다. [docker-compose.rocm.yml](docker-compose.rocm.yml)에 반영 |
| **해상도 캡** | ✅ 채택 | `box` 300k. `pow2`는 배율이 2의 거듭제곱뿐이라 예산의 최대 4배를 버린다 — 302k 크롭이 150k 캡에서 75k로 접혀 4줄이 1줄로 잘렸다 |
| **llama.cpp 런타임 교체** | ✅ 채택 10x | per-crop 1745→168ms, VRAM 4.3배 절감, 꼬리 지연 16x. 정확도는 실질 동등(42개 중 35개 동일/표기차, 개선 3 대 악화 4) |
| **GPU 핀을 env로** | ✅ 필수 4.4x | `--device`는 LM 레이어만 제한한다. vision 인코더(mtmd)는 제한을 안 받고 스스로 옆 GPU를 고른다 |
| **멀티워커 W4·K2** | 🔸 transformers 한정 1.5x | K(크로스이미지 오버랩)가 없으면 크롭 천장에 걸려 W만 올려도 1.11x뿐 |
| **동시성 (llama.cpp 슬롯)** | ❌ 실측 폐기 — 이득 0 | 슬롯 4개가 균등히 쓰이는데 처리량이 안 늘고(5.76 → 5.53 → 5.26) 요청당 디코드만 3.66 → 51.59 ms/token으로 나뉜다. **c=1에서 이미 카드 포화** |
| **컨텍스트 폭 `-c`** | 🔸 속도 무관 | 슬롯당 32,768 → 2,048(16배)에 변화 없음. `-c 8192`는 속도가 아니라 "워크로드 최소"로 채택(실제 요청 ~250 토큰) |
| **`image_min_pixels` 하향** | ❌ 실측 폐기 — 출력이 바뀐다 | +20~25%(188→64→32 토큰)가 실재하고 min이 반토막인데 max는 그대로다. 그런데 42 크롭 중 **20~21개에서 문자가 달라지고**, 64와 32의 오독 집합이 거의 같아 값을 올려 타협할 수 없다. CLI `--image-min-tokens`는 첫 요청에서 GPU가 죽어 아예 못 쓴다 |
| **crop 배치** | ❌ 폐기 | 공정 측정(같은 크롭·캡 대칭·`no_grad`)에서 per-crop보다 **1.3x 느리다**. B≥8에선 출력까지 조용히 깨진다 |
| **LM 양자화 Q8_0** | ✅ 채택 — BF16 대비 **1.19~1.22x** | per-crop max 315 → 239ms. 출력은 **42개 중 41개가 BF16과 바이트 동일**(남은 1개도 2자 차)이고 VRAM도 417MB 덜 쓴다. 세 후보 중 **유일하게 대가가 없다.** 프로덕션이 2026-07-25부터 이 값이다 |
| **LM을 Q4까지 내리기** | ❌ 실측 폐기 — 이득 **0** | 가중치를 40% 더 줄여도 0.6%(런 간 편차 이하)다 — decode가 Q8_0에서 **이미 대역폭 바운드를 벗어났다.** 그런데 출력은 16/42가 바뀐다 |
| **mmproj 양자화** | ❌ 실측 폐기 — 이득 **0** | 만들어서 재봤다(882→597MB). 순차 3회 평균 5.969 → 6.009 crops/sec로 **+0.7%인데 구간이 겹치고**, 출력은 41/42 동일 — 무해하지만 무익. prefill은 가중치를 한 번 읽고 400토큰을 계산하므로 **읽기를 0으로 만들어도 상한이 2.6%**다. ※ 변환하려면 파인튜닝 저장소의 `vision_config.architectures`를 `SiglipVisionModel` → `PaddleOCRVisionModel`로 고쳐야 한다(mmproj 재생성 경로이기도 하다) |
| **`torch.compile` / HIP graph** | ❌ 실측 폐기 | 벽을 다 넘어도 1.11x뿐 + 출력 2/8 오독 + shape당 ~11s 컴파일이라 동적 해상도에서 상각 불가 |
| **MI50로 recognize** | ❌ 폐기(torch 한정) | torch rocm7.0 rocBLAS에 gfx906 Tensile 라이브러리가 없어 첫 matmul에서 죽는다. llama.cpp는 gfx906에서 돈다 |
| vLLM / SGLang / FastDeploy / ONNX / OpenVINO | ❌ 조사 단계 배제 | RDNA4 vLLM은 기동 버그 + 커널 부재(커뮤니티 실측 llama.cpp Vulkan이 29% 빠름), FastDeploy AMD 미지원, ONNX export 경로 없음, OpenVINO는 Intel 전용 |

## 왜 튜닝으로는 안 됐나 (진단)

캡을 켠 transformers 스택에서 per-crop의 **~95%가 decode**였고, 그 decode는 대역폭도 연산도 아닌 **호스트 측 오버헤드**였다 — steady/token이 크롭 크기와 무관하게 flat ~64ms인데 그중 weight read 4% + compute <1%. **카드 대역폭의 5%만 쓰고 있었다.** 그래서 torch 안의 레버(양자화·`torch.compile`·더 큰 카드)가 전부 죽고, 답이 런타임 교체가 됐다.

llama.cpp로 옮긴 뒤 구성이 뒤집혀 **이제 vision prefill이 per-crop의 2/3**다.

## CPU 경로 (manga-ocr) — 별도 결론

- **싱글스레드 워커 풀이 이득**: `8w×1t`가 `1w×전코어` 대비 **1.88x**(8C16T 기준).
- **물리 코어가 단위**, 하이퍼스레드는 손해(`8w×1t` > `8w×2t` > `16w×1t`).
- **CPU 핀 고정은 무효**(±2.5% = 노이즈) → 병목이 코어 배치가 아니라 메모리임을 역으로 확정. 최선 ~1.9x가 대역폭 천장이다.

## 남은 일

- ~~**`image_min_pixels`**~~ **측정 완료 → 기각 (2026-08-05)** — 속도는 실재했다(+20~25%, mmproj 바닥 147,384 → 50,176 → 25,088). 대가가 크다: 42 크롭 중 프로덕션과 바이트 일치가 12개뿐이고, 표기 흔들림을 정규화해도 **20~21개에서 문자가 다르다.** 64토큰과 32토큰의 오독 집합이 거의 같아 **중간값 타협이 안 된다** — 문제는 얼마나 낮췄나가 아니라 바닥을 건드렸는가다. 되살리려면 106 크롭 인간 채점이 선행돼야 한다. [decode-bound §10](packages/scanlation-server/tools/recognize-decode-bound.md)
- **recognize에서 살 수 있는 속도는 남지 않았다** — 캡·동시성·`-c`·`image_min_pixels`·양자화가 전부 닫혔다(2026-08-05). prefill은 per-crop의 2/3인데 연산이고, decode는 Q8_0에서 이미 대역폭 바운드를 벗어났다. **다음 이득은 recognize 안이 아니라 translate(62%)·detect(14.4%)에 있다.**
- ~~**llama-swap으로 유휴 전력 회수**~~ **불필요해졌다** — systemd socket activation이 같은 일을 한다(유휴 5분에 프로세스가 내려가고 VRAM 3.74GB → 0.06GB, 카드는 D3cold로, 콜드 스타트 ~2초). [translate-ollama-gfx906.md](packages/scanlation-server/tools/translate-ollama-gfx906.md) · [deploy/](deploy/). ※ [TODO](TODO.md)의 llama-swap 항목은 목적이 다르다(`/admin`에서 여러 모델 스왑) — 그건 아직 열려 있다.
- **모델 배포가 서버 관리자 몫**이 됐다(GGUF 교체·GPU 선택 = `llama-server` 커맨드라인). mmproj를 다시 뽑아야 하면 config의 `vision_config.architectures`를 고쳐야 한다 — 레시피는 [decode-bound §10](packages/scanlation-server/tools/recognize-decode-bound.md).

---

# 3. translator — gemma-4-26b-a4b-manga-translate on MI50

## 결론

| 항목 | 값 |
|---|---|
| 백엔드 | **llama.cpp + Vulkan(RADV)**. ROCm도 되지만(§ROCm 재도전) 빠르지 않고, **ollama는 시도 후 기각**했다 — 옆 카드의 recognize를 죽인다([translate-ollama-gfx906.md](packages/scanlation-server/tools/translate-ollama-gfx906.md)) |
| 모델 | **`perennialtech/gemma-4-26b-a4b-manga-translate-gguf`** Q4_0 + mmproj BF16 — 쪽 그림을 함께 읽는다. 394줄 가운데 틀린 줄이 앞 모델 37개에서 22개로 준다([translate-quality.md](packages/scanlation-server/tools/translate-quality.md)) |
| 앞 모델 | **`unsloth/gemma-4-26B-A4B-it-qat-GGUF`** — MoE(active 4B)라 26B인데도 빠르고 32GB에 넉넉, QAT quant. `llama.cpp-gemma-4-26B-A4B.service`를 켜고 `/admin`에서 `llama.cpp` 번역기를 고르면 쓴다(두 유닛은 함께 뜨지 않는다) |
| 실측 | decode **75 t/s**(100W, 초안 모델 없이). 앞 모델은 100W에서 80.5, 150W에서 89.3 t/s(`--parallel 4` 기준선. 초기 raw 검증 89.88) · 대안 백엔드는 HIP 88.1 / ollama 83.4. 이 절의 커널·대역폭·백엔드 분석은 앞 모델로 쟀다 |
| 초안 모델 | **기본 Gemma 4 26B-A4B의 MTP 초안, 두 토큰까지** — decode가 75 → 94 t/s로 오르고 번역은 그대로다. 세 토큰은 89 t/s로 덜 빠르다 |
| 그림 미리 읽기 | **글자를 인식하는 동안 쪽 그림을 읽혀 둔다** — 한 쪽씩 볼 때 0.7~0.8초 준다. 번역 자리가 비어 있을 때만 한다 |
| 비전 인코더 | **9060 XT** — `--mmproj-device`. 네 컷 여섯 쪽이 21.6 → 18.5초. 카드는 그대로 D3cold까지 간다. 글자 인식과 겹쳐 도는 것은 [deploy/README.md](deploy/README.md)의 「9060 XT 줄」 |
| 기다리는 쪽의 그림 | **번역 차례가 오기 전에 바꿔 둔다** — 열두 쪽이 52.0 → 49.2초. llama.cpp를 고쳐 쓴다([deploy/README.md](deploy/README.md)의 「번역용 llama.cpp 빌드」) |
| idle 언로드 | **적용 안 함** — amdgpu가 MI50엔 런타임 PM을 안 켜서(`control=on`, auto는 Vega20의 BACO를 대상에서 뺀다) D3에 못 가므로 VRAM을 놓아도 전력 이득이 없고, 첫 요청 재로드(~5초)만 붙는다. 절전이 실이득인 recognize(9060 XT)에는 socket activation으로 적용했다 |
| 파이프라인 효과 | 이전 GPU(ollama) 대비 translate **1.62x**(1509 → 933ms 평균) |
| thinking | **off가 필수** — 플러그인 `think` 기본 False. 켜면 같은 페이지가 958ms → 26.6초 |
| 폭주 방어 | 플러그인 `dry_multiplier` 0.8(근본) + 유닛 `--n-predict 1024`(백스톱) |
| 전력 캡 | **100W** — 여덟 쪽 묶음이 84°C쯤에서 끝난다. 한 권을 쉬지 않고 번역하면 100°C까지 오른다([cooling-mi50-fans.md](packages/scanlation-server/tools/cooling-mi50-fans.md)의 「쉬지 않고 번역하면」). 150W는 225W와 속도가 같지만 더 뜨겁다 |
| 서버 설정 | `-c 16384 --parallel 4` — 슬롯 비용은 4→8 사이가 절벽(-17%)이고 1~4는 평평하다 |
| GPU 핀 | 두 llama-server를 각각 **`Environment=GGML_VK_VISIBLE_DEVICES=<N>`** 로. `--device`만 쓰면 비전 인코더(mtmd)가 다른 카드로 샌다. translate는 두 카드를 보이게 하고 `--device`와 `--mmproj-device`를 함께 적는다 |
| 운영 동시성 | **2** — 서버 게이트 `translate_concurrency`. 여덟 쪽이 1 → 39.7초, 2 → 30.9초, 4 → 28.1초인데 4는 첫 쪽이 5.6초 늦게 나오고 더 뜨겁다 |

**한 줄: gfx906에서 막힌 건 하드웨어가 아니라 런타임 패키징이었다.** ollama·llama.cpp 모두 **그 arch를 타깃으로 직접 빌드하면 ROCm으로 돈다**(`GPU_TARGETS`/`CMAKE_HIP_ARCHITECTURES=gfx906`). 배포 바이너리에 gfx906 코드가 없었을 뿐이고, 시스템 rocBLAS는 EPEL 7.2.0에서도 gfx906 커널 156개를 싣고 있어 되공급도 불필요하다. Vulkan(RADV)은 arch 비의존이라 지금도 유효한 대안이다 — 실제로 recognize는 Vulkan을 쓴다.

## 느렸던 원인은 grammar가 아니라 reasoning이었다

파이프라인 translate가 페이지당 10초를 넘던 시절, 의심은 grammar-constrained JSON + gemma 256k vocab이었다. **스키마 유/무 curl 비교로 기각**됐다(6.0s vs 6.9s, ~1s 차). 실제 범인은 gemma-4가 reasoning 모델이고 thinking이 켜져 있어 "2단어 번역"에도 300토큰씩 따지던 것이다.

- **`strip_think`처럼 생성 뒤 잘라내는 건 속도에 무효** — 생성 자체를 막아야 한다. 그래서 옵션을 제거하고 `think`(=`enable_thinking`) 토글로 옮겼다.
- **서버 `--reasoning-budget 0`은 채택하지 않았다** — 하드 캡이라 per-request `enable_thinking`을 덮어써 `/admin` 토글을 죽인다. 제어는 플러그인 쪽에 둔다(Option B).

## 대역폭 지붕 — decode는 peak의 19%다

토큰당 읽는 바이트를 **프로덕션 GGUF의 텐서 합**에서 직접 구한 값(추정 아님, 658 텐서). 128 전문가 중 8개 활성이라 총 14.25GB 중 15%만 읽는다.

| | 값 |
|---|---|
| 토큰당 (dense 1.39GB + 활성 전문가 0.80GB) | **2.19 GB** |
| MI50 peak | 1024 GB/s |
| **이론 천장** | **~468 t/s** |
| 실측 / 실효 대역폭 | 89.3 t/s / ~196 GB/s |
| **peak 대비** | **19%** |

**같은 llama.cpp가 9060 XT에서는 65%를 낸다** — B=1 decode가 현실적으로 닿는 영역이 그쯤이므로 translate는 3배 이상을 흘리고 있다.

**그런데 그 격차는 대역폭 효율이 아니다.** KV(할당 4096 전폭 0.88GB)를 전부 낭비로 치고 대역폭을 이론 peak로 쳐도 메모리는 토큰당 11.2ms 중 **3.0ms(27%)**뿐이다. 소거하면 **연산 바운드 아님**(150W 캡 비용 0)이고 **백엔드 문제도 아니다**(HIP 88.1 ≈ Vulkan 89.3).

**커널 프로파일이 범인을 확정했다 (2026-08-06).** `GGML_VK_PERF_LOGGER=1` 계측에서 토큰당 커널은 **1,172개**, 커널 GPU 시간 합은 **12.378ms**로 스텝의 **94.5%**다 — **커널 밖 디스패치 갭은 5.5%**뿐이라 "디스패치 지연이 범인" 가설은 기각된다. 시간은 커널 안에서, 그중 **잔 커널**에서 나간다: `RMS_NORM_MUL`이 211회에 **2.02ms(16.4%)**로 최대 단일 항목이고 실효 대역폭이 1.1GB/s다. 반대로 굵은 커널은 멀쩡하다 — 출력 로짓(415MB)을 688µs에 = **603GB/s(peak의 59%)**로, 9060 XT의 65%와 같은 영역이다. 상세·재현은 [translate-gpu-mi50.md](packages/scanlation-server/tools/translate-gpu-mi50.md).

| 레버 | 회수 가능분 |
|---|---|
| `-c` 하향 — ❌ 미채택(요청 크기에 상한이 없다) | 스텝의 **3.6%** (`FLASH_ATTN_EXT` 실측) |
| 서브밋 배칭·동기화 축소 | 스텝의 **5.5%** (디스패치 갭 전부) |
| 잔 커널 융합 — 상류 llama.cpp 몫 | 잔 커널이 스텝의 **~1/3** |

**앞 구성에서 translate decode를 완전히 고쳐도 파이프라인 상한은 1.7배**(페이지 2101.6 → ~1240ms)다. 유도·재현은 [translate-gpu-mi50.md](packages/scanlation-server/tools/translate-gpu-mi50.md).

## 동시성과 열

**파이프라인 동시성 스윕**(21장 챕터, DRY·150W 캡, ARCTIC S4028-15K 맨팬 1개 ~6,500rpm, recognize는 9060 XT. 2026-07-26, 회차별 개별 실행):

| 동시성 | wall-clock | 처리량 | detect+recognize 평균 | translate 평균 | max junction |
|---|---|---|---|---|---|
| 1 | 33.4s | 0.628 p/s | 551ms | 1020ms | 75°C |
| 2 | 24.8s | 0.847 p/s (×1.35) | 623ms | 1592ms | 77°C |
| **4** | 16.0s | **1.309 p/s (×2.08)** | 794ms | 2103ms | 74°C |

**글만 보내는 gemma-4-26B-A4B는 이 냉각에서 동시성 4로 crit 없이 완주한다.** 쪽 그림을 보내는 지금 모델의 값은 2다([translate-quality.md](packages/scanlation-server/tools/translate-quality.md)의 「채택한 번역기의 설정 값」). 처리량은 translate 포화 천장(1.64 req/s)의 80%고 남은 격차는 prefill 고정비 + d+r 직렬 구간의 몫이다. 이 스윕은 실운영 게이트 그대로를 통과했다(`translate_concurrency` 4; 활성 recognizer(llama.cpp)는 풀 override가 없어 d+r **직렬** — state의 2/4 override는 비활성 torch 엔진 몫). 첫 conc2는 0.715로 나왔는데 실행 순서 캐시 편향(교훈 4)이었고, 표준은 웜 재실행 값이다.

**단, 동시성 4는 냉각에 걸려 있다.** 케이스 팬만 쓰던 구성에서는 같은 스윕의 conc4가 20초 만에 junction crit(100°C)에 닿아 스로틀이 개입했고, 그래서 운영값이 2였다. 팬이 빠지거나 duty가 떨어지면 4는 다시 안전하지 않다([cooling-mi50-fans.md](packages/scanlation-server/tools/cooling-mi50-fans.md)).

**공급을 포화시킨 격리 측정**(백로그 무한 공급 가정, [bench_translate_concurrency.py](packages/scanlation-server/tools/bench_translate_concurrency.py))에서는 P4가 P2 대비 **+22%**가 실재한다(1.23 → 1.49 req/s). 수확체감의 절반은 요청당 유니크 프롬프트의 **prefill 고정비**라 슬롯을 늘려도 안 줄어든다. 냉각 1차 보강 후 재실측(2026-07-26, 맨팬 ~6,500rpm)은 **스로틀 없이 P1/P2/P4 완주 — 1.03/1.39/1.64 req/s(피크 81/89/78°C)**. 구 수치는 부분 스로틀 속의 값이었고, 천장은 **1.64 req/s**다.

**서버 설정 비용** — `-c`도 `--parallel`도 필요 최소로 둔다.

- **`-c`는 워크로드가 요구하는 최소로.** MI50 Vulkan(비-FA 경로)은 디코드 스텝마다 어텐션이 **할당된 KV 폭 전체**를 상대해, 시퀀스가 짧아도 `-c`에 비례해 느려진다(16k→32k = **-42%**).
- **`--parallel`도 최소로.** 슬롯 자체가 고정비라 활성이 4개여도 8슬롯이면 느리다. 건강 카드에서 슬롯 수만 스윕한 단일 스트림 decode: **P4 89.3 / P2 88.9 / P1 87.4 / P8 73.7 t/s** — 1~4는 평평하고 **4→8이 절벽(-17%)**이다. `translate_concurrency`가 4이므로 8슬롯은 절반이 놀면서 비용만 낸다. **`--parallel 4` 확정.**

**모델 A/B** — `--parallel 4` 고정, 600토큰 정상상태 decode:

| 모델 | decode |
|---|---|
| **`unsloth/gemma-4-26B-A4B-it-qat` UD-Q4_K_XL (프로덕션)** | **89.3 t/s** |
| 같은 repo의 이전 리비전 blob | 89.3 t/s (차이 없음) |
| `VladimirGav/gemma4-26b-16GB-VRAM` (ollama 시절 quant) | 66.3 t/s (**-26%**) |

**`-hf`는 리비전을 조용히 따라간다** — repo가 같은 파일명·같은 크기로 재업로드하면 캐시에 스냅샷이 둘 생기고 `refs/main`이 새 쪽을 가리킨다. 성능 이상을 볼 땐 blob 해시부터 확인한다.

## 냉각 — 지금의 진짜 블로커

MI50는 패시브 서버 카드라 **능동 공랭이 필수**다. 무냉각 지속 부하가 과열 → PCIe 버스 이탈 → amdgpu hang으로 이어진 실측이 있고, 포화 벤치 연타 뒤엔 **성능 latch**도 관측됐다 — 클럭·PCIe·전력 캡이 전부 정상인데 단일요청 decode가 89~95 → **62~64 t/s로 잠기고 idle로는 안 풀린다**(재부팅으로 즉시 복구). 판별기는 [diag_runaway.py](packages/scanlation-server/tools/diag_runaway.py) 1발이고, 판독은 `--parallel 4` 기준 3단계다: **~90 = 건강 / ~80~85 = 건강+열**(고온 누설전류가 클럭을 깎는 가역 효과) **/ ~62~64 = latch → 재부팅.**

**단, 판독 전에 슬롯 수부터 본다.** 오래 미해결로 남아 벤치를 중단시켰던 "상한 ~74"는 카드가 아니라 **유닛이 `--parallel 8`로 드리프트한 것**이었다 — 콜드 부팅으로도 안 풀렸고 열·클럭·캡·PCIe가 전부 정상이었으며, 슬롯을 4로 되돌리자 89.3으로 복귀했다. 서멀 인터페이스 열화 가설은 기각됐고 벤치는 재개 가능하다. 이 드리프트는 재발한다 — 2026-07-26에도 프로덕션 유닛이 8인 채 돌던 걸 열 벤치의 73.6 t/s가 다시 잡아 유닛과 deploy 예시를 4로 고정했다(89.7 복귀).

- **보드는 GPU 온도를 모른다** — SYS_FAN 헤더는 CPU/보드 온도로 돈다. BIOS 팬커브로는 해결 불가, `fancontrol`로 `amdgpu` 온도에 매핑해야 한다.
- **판단 기준은 `junction`(temp2)과 `mem`(temp3)** — `edge`는 느긋하다. Vega20는 HBM2가 먼저 병목되는 경우가 많다.
- 확정 하드웨어: ARCTIC S4028-15K + 3D 프린팅 쉬라우드, **소음 상한 8,000~9,000 rpm**(냉각 설계의 하드 제약). **운영은 맨팬 1개**(SYS_FAN2, `nct6687` + `msi_fan_brute_force=1`)이고 **`fancontrol`이 junction에 매핑**해 유휴 1,587rpm ~ 상한 4,983rpm으로 돈다. 이 상태로 포화 P1/P2/P4·파이프라인 conc4가 완주한다(16~42초 버스트, 피크 ≤89°C).
- **수 분 지속 부하는 맨팬으로 못 잡는다.** 3분 풀로드에서 junction이 50초 만에 96°C에 닿고, 팬 상한을 5,208 → 7,075rpm으로 올려도 1°C밖에 안 내려간다. **전력 캡도 레버가 아니다** — 120W는 10초를 벌 뿐이고 100W라야 135초(토큰 90.7 → 80.5 t/s)지만 그래도 3분을 못 버틴다. 열이 나는 양이 아니라 **빼내는 양이 병목**이라 쉬라우드(Task 3)가 답이고, 운영 캡은 100W다(2026-12-21, [cooling-mi50-fans.md](packages/scanlation-server/tools/cooling-mi50-fans.md) §하드웨어 확정 사항). MI50은 **온도 스로틀이 없어** 완충도 없다 — 지속 부하를 돌리게 되면 온도 가드(Task 5)가 먼저다([cooling-mi50-fans.md](packages/scanlation-server/tools/cooling-mi50-fans.md)).

## ROCm 재도전 — 실험 완료: 된다, 그러나 빠르지는 않다

"gfx906 = ROCm 불가"는 과한 결론이었다. 실측 결과([translate-gpu-mi50-rocm.md](packages/scanlation-server/tools/translate-gpu-mi50-rocm.md)):

- **된다. 패치도 되공급도 필요 없었다** — `-DGGML_HIP=ON -DGPU_TARGETS=gfx906` 빌드로 warmup이 그냥 통과했다. 이 문서가 유력하게 봤던 **`SOLVE_TRI` 오컴파일 가설은 불필요**했고, 과거 "HIP는 segfault"의 원인은 **빌드 타깃이 `gfx1200`이었던 것**으로 보인다(MI50용 코드가 없는 바이너리로 시험한 셈).
- **성능은 동률** — decode 88.1 vs Vulkan 89.3, prefill 412.5 vs 410.3. 기대했던 **prefill 우위는 1.13x에 그쳐** 채택 기준(1.3x) 미달이다.
- **배칭 스케일은 당시 측정 불가였다** — P2·P4 포화가 62~65°C에서 시작해도 각각 94·96°C에 닿아 중단됐고, 완주 가능한 건 P1뿐(그마저 43초 연속 부하로 101°C). 냉각 1차 보강 후 완주 실측은 §번역 GPU의 포화 절 참조.
- **그래서 백엔드는 Vulkan을 유지한다.** ROCm이 열어준 선택지(ollama)도 시도했지만 옆 카드의 recognize를 죽여 기각했다([translate-ollama-gfx906.md](packages/scanlation-server/tools/translate-ollama-gfx906.md)).

## 남은 일

- ~~다음 레버(파이프라인의 62%)~~ **실측 완료 (2026-07-26)** — 공급 교체(recognize GPU)의 몫이 파이프라인에서 확인됐다: conc1 0.494 → 0.628, conc4 1.05 → **1.309 p/s**. 남은 격차(천장 1.64의 20%)는 prefill 고정비와 d+r 직렬 구간의 몫이다.
- ~~**`-c` 하향 스윕**~~ — ❌ **실측 폐기 (2026-08-06).** 요청은 페이지 단위 배치라 크기가 리전 수를 따라가는데 **상한이 없다.** 프로덕션 캐시 824페이지의 최대(64리전)를 프로덕션 모델로 토크나이즈하면 **프롬프트 849 + 출력 870 = 1719 토큰**이고, 이는 `-c 8192`(슬롯당 2048)의 **84%**다. 초과하면 서버가 프롬프트를 자르지 않고 HTTP 400으로 거절해 배치가 per-text로 폴백하므로 결과는 정확하지만 그 페이지가 N회 순차 요청이 된다. **스텝의 8%를 사자고 열 경로가 아니다** — 내리려면 배치 상한이 먼저다([translate-gpu-mi50.md](packages/scanlation-server/tools/translate-gpu-mi50.md)).
- ~~**디스패치 프로파일 (가설 확증)**~~ **완료 (2026-08-06) — 가설 기각.** 커널 밖 갭은 5.5%뿐이고 스텝의 94.5%가 커널 안이다. 범인은 디스패치가 아니라 **잔 커널**(`RMS_NORM_MUL` 211회 = 16.4%)이고, 굵은 커널은 603GB/s로 정상이다. "모델을 바꿔야 하나"의 답은 **구조**다 — hidden 2816에 레이어당 norm이 여럿인 형태가 이 카드에서 비싸다. 다만 교체가 곧 이득은 아니다: 같은 카드에서 dense gemma-2-9b는 효율이 28%로 높아도 절대 속도는 53.6 t/s로 더 느리다. 설정으로 살 수 있는 몫은 5.5%가 상한이고, 남은 레버는 상류 llama.cpp의 커널 융합이다.
- **translate에 idle 언로드는 두지 않는다** — MI50가 D3에 못 가서 VRAM 회수의 절전 이득이 0이고, 첫 요청 재로드(~5초)만 붙는다. 다만 못 가는 이유는 **카드 능력이 아니라 amdgpu 기본값**이다(2026-08-09 확인): `runpm=-1`(auto)이 Vega20의 BACO를 대상에서 빼서 `Runtime PM not available` → `control=on`이 된다. `amdgpu.runpm=1`로 열면 카드는 BACO로 잠들지만 **잠든 뒤 첫 요청에 서버 전체가 멈춘다**(2026-10-08, 커널 6.12.0-233.el10 — 잠들 때 `psp gfx command UNLOAD_TA failed (0x117)`, 복귀 순간 시스템 정지, 전원 차단으로만 복구). 이 길은 쓰지 않는다. 근거는 [translate-ollama-gfx906.md](packages/scanlation-server/tools/translate-ollama-gfx906.md) §최종 절전 상태.
- ~~냉각 보강 → 포화·파이프라인 동시성 재평가~~ **완료 (2026-07-26)** — 맨팬 1개(~6,500rpm)로 포화 P1/P2/P4 완주(천장 1.49 → **1.64 req/s**), 파이프라인 conc4 **1.309 p/s**(피크 74°C, crit 해소). 남은 것: 쉬라우드 A/B·`fancontrol`([cooling-mi50-fans.md](packages/scanlation-server/tools/cooling-mi50-fans.md) Task 2~5), **수 분 지속 부하 검증**(지금까지는 16~42초 버스트).
- ~~**recognize를 온디맨드로**~~ **완료** — systemd socket activation(socket + `systemd-socket-proxyd --exit-idle-time=5min` + `StopWhenUnneeded`)으로 8090을 온디맨드화했다. 유휴 시 3.74GB → 0.06GB, 콜드 스타트 2.0초. 공개 포트가 그대로라 플러그인 설정은 안 바뀐다. ※ **recognize를 ollama로 옮기는 건 불가** — ollama 변환기가 `PaddleOCRVLForConditionalGeneration`을 지원하지 않고, 이미 있는 mmproj GGUF를 붙일 Modelfile 지시자도 없다(bare GGUF는 `model does not support multimodal requests`).

---

# 4. 교차 교훈 — 측정 방법론

이 저장소의 측정은 여러 번 틀렸고, 틀린 방식이 반복된다. 새 벤치를 짜기 전에 읽을 것.

1. **플래그 A/B는 OFF 기준선을 따로 잰다.** AOTriton을 "무효"로 판정했던 근거가 **플래그를 켠 채 두 번 돌려 같은 값이 나온 것**이었다(비교 기준이던 이전 baseline도 켜진 값). 가진 숫자가 전부 ON이라 정보가 0이었고, 그 오판으로 이후 측정이 3.7배 느린 상태에서 진행됐다.
2. **프롬프트 캐시를 맞춘다.** llama-server가 데워진 런과 재시작 직후 런은 다른 값을 낸다 — 같은 결론(translate 바운드)이라도 숫자가 20% 틀렸다(1082ms·57% → 1294ms·62%).
3. **스윕끼리 가로질러 비교하지 않는다.** 다른 날·다른 설정의 표를 나란히 놓으면 baseline이 달라진 것을 레버 효과로 읽는다(배치의 2.04x가 stale이 된 경위).
4. **열 상태를 측정 조건에 넣는다.** 연속 실행하면 마지막 패스는 열 손해, 직전 패스가 많은 패스는 캐시 이득 — 서로 반대 방향이라 순서 역전까지 만든다(첫 시도에서 P2가 P4를 이기는 가짜 결과). **P별 개별 실행 + 동일 냉각 시작점(junction 60°C) + 자체 워밍업**이 공정 프로토콜이다.
5. **비교군의 설정을 대칭으로 맞춘다.** 배치 측정은 네 결함을 동시에 안고 있었다 — stale baseline, 한쪽만 캡 적용, 서로 다른 크롭 표본, `no_grad` 누락. 걷어내니 결론이 뒤집혔다.
6. **작은 표본에서 개별 항목으로 튜닝하지 않는다.** 다운스케일 모드 비교에서 1픽셀 차이(281×533 vs 280×532)가 개별 크롭의 성패를 갈랐다. 24개 표본에서 믿을 신호는 **계열의 서열**뿐이다.
7. **하드웨어를 의심하기 전에 설정 드리프트를 확인한다.** 한 주 넘게 벤치를 세워둔 "카드가 ~74 t/s에 잠겼다"는 실제로 유닛의 `--parallel 8`이었다. 이 저장소에서 가장 큰 배수들(flash 3.7x, GPU 핀 4.4x)도 전부 튜닝이 아니라 **잘못 걸린 설정을 고친 것**이다 — 이상한 숫자를 보면 먼저 실행 중인 커맨드라인과 env를 그대로 출력해 본다.
8. **도는 코드가 리포지토리의 코드라고 가정하지 않는다.** 플러그인은 `/plugins` 볼륨에서 임포트되므로 `git pull` + 컨테이너 재빌드로도 **옛 코드가 그대로 살아 있다.** 이번엔 그게 recognize를 계속 실패시켰고, 워커가 에러를 던지려다 죽어 `BrokenProcessPool`이 되면서 진짜 원인까지 가렸다. 판별은 해시 비교(`docker exec … md5sum /plugins/…` vs 리포지토리), 해결은 `force: true` 재설치 **+ 서버 재시작**이다.
9. **계산으로 낸 예측을 결론으로 쓰지 않는다.** Q4의 이득을 "per-crop 15%"로 적어둔 근거는 대역폭 계산이었는데 실측은 **0%**였다. 같은 계산이 Q8_0에 대해서는 맞았다(예측한 폭 그대로 1.22x). 모델이 맞는 구간과 깨지는 구간이 있고 **어디서 깨지는지는 재봐야 안다** — 여기선 Q8_0 지점에서 decode가 대역폭 바운드를 벗어난 게 경계였다.
10. **측정이 중간에 끊긴 값을 사실로 쓰지 않는다.** "P1은 68°C까지만 오른다"고 판단해 온도 가드를 뺐는데, 그 68°C는 **일찍 잘린 실행의 피크**였다. 완주하면 43초 연속 부하로 101°C까지 간다 — 잘린 런의 최대값은 그 런이 도달할 수 있었던 값이 아니다.

---

# 5. 도구 색인

| 도구 | 무엇을 재나 |
|---|---|
| [run_report.py](packages/scanlation-server/tools/run_report.py) | 파이프라인 end-to-end, 스테이지별 분해(`--parallel` / `--no-translate`) |
| [compare_models.py](packages/scanlation-server/tools/compare_models.py) | 검출·인식 모델 대결 하네스(`ocrbatch`/`consolidate`, 채점 HTML) |
| [bench_recognize_threads.py](packages/scanlation-server/tools/bench_recognize_threads.py) | CPU recognize 워커×스레드 스윕 |
| [bench_recognize_batch.py](packages/scanlation-server/tools/bench_recognize_batch.py) | crop 배치 스윕 |
| [bench_recognize_gpu_concurrency.py](packages/scanlation-server/tools/bench_recognize_gpu_concurrency.py) | GPU 멀티워커·캡·`--profile-decode` |
| [bench_recognize_llamacpp.py](packages/scanlation-server/tools/bench_recognize_llamacpp.py) | llama.cpp recognize per-crop |
| [bench_recognize_compile.py](packages/scanlation-server/tools/bench_recognize_compile.py) | `torch.compile` 프로브 |
| [bench_translate_concurrency.py](packages/scanlation-server/tools/bench_translate_concurrency.py) | 포화 공급 translate 스케일링 |
| [bench_occupancy.py](packages/scanlation-server/tools/bench_occupancy.py) | 워커 풀 점유율 |
| [diag_batch.py](packages/scanlation-server/tools/diag_batch.py) · [diag_runaway.py](packages/scanlation-server/tools/diag_runaway.py) | 배치 공정 비교 · 폭주 관측 |

## 관련 문서

- 남은 최적화 후보의 위험·규모별 분류 — [PERFORMANCE_PLAN.md](PERFORMANCE_PLAN.md)
- 설계(역할 분리·플러그인 구조) — [SCANLATION_DESIGN.md](SCANLATION_DESIGN.md)
- 운영·배포 — [README.md](README.md) · [deploy/](deploy/)
