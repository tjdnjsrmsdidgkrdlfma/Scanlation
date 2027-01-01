# 호스트 배포 — 유닛과 모델 레이아웃

컨테이너 밖(호스트)에서 도는 것들의 설정 예시. 서버 컨테이너 자체는 [docker-compose.yml](../docker-compose.yml), 성능 결론은 [BENCHMARKS.md](../BENCHMARKS.md).

## 유닛

| 파일 | 역할 | enable |
|---|---|---|
| `llama.cpp-gemma-4-26b-a4b-manga-translate.service.example` | translate llama-server, 쪽 그림을 읽는 만화용 Gemma 4 (:8080, MI50) | ✅ |
| `llama.cpp-gemma-4-26B-A4B.service.example` | translate llama-server, 기본 Gemma 4 (:8080, MI50) | ✗ (위와 둘 중 하나만) |
| `llama.cpp-PaddleOCR-VL-1.8-manga-yomiframe-v2.socket.example`과 `-proxy`·`-watchdog`·본체 `.service.example` | recognize YomiFrame v2 (:8092, 뒤 포트 8093). 아래 PaddleOCR-VL-For-Manga 한 벌과 짜임이 같다 | ✅ socket만 |
| `llama.cpp-PaddleOCR-VL-For-Manga.socket.example` | recognize 진입점 (:8090) | ✅ **이것만** |
| `llama.cpp-PaddleOCR-VL-For-Manga-proxy.service.example` | 유휴 종료 프록시 | ✗ (socket이 띄움) |
| `llama.cpp-PaddleOCR-VL-For-Manga.service.example` | recognize llama-server (:8091) | ✗ (proxy가 띄움) |
| `llama.cpp-PaddleOCR-VL-For-Manga-watchdog.service.example` | 9060 XT 컴퓨트 링 행 시 llama-server SIGKILL | ✗ (recognize 서버가 띄움) |
| `llama.cpp-PaddleOCR-VL-For-Manga.service.d/gpu-hold.conf.example` | recognize 서버를 9060 XT 줄에 세운다 — 곁 유닛을 `Requires=`·`After=` | drop-in (아래 「9060 XT 줄」) |
| `llama.cpp-PaddleOCR-VL-For-Manga-proxy.service.d/gpu-hold.conf.example` | 거절된 시작이 프록시를 막지 않게 `StartLimitIntervalSec=0` | drop-in |
| `llama.cpp-PaddleOCR-VL-For-Manga.socket.d/gpu-hold.conf.example` | 카드가 바쁠 때 연결을 바로 닫고(`FlushPending=yes`), 거절이 잇달아도 소켓이 꺼지지 않게(`TriggerLimitIntervalSec=0`) | drop-in |
| `gpu-hold@llama.cpp-PaddleOCR-VL-For-Manga.service.d/gpu-hold.conf.example` | 곁 유닛 — recognize 대신 9060 XT 줄을 쥔다. 이 파일은 줄에 보일 이름 | ✗ (recognize 서버가 띄움) |
| `GPU-powercap.service.example` | 부팅 시 전력 캡 | ✅ |
| `nct6687-load.service.example` | MI50 팬 제어용 `nct6687` 로드(재시도) | ✅ |
| `mi50-fan.service.example` + `mi50-fan.example` | MI50 junction 온도로 팬(`pwm4`) 제어 | ✅ |
| `ollama.service.example` | **미배포** — 기각 기록용 | ✗ |

**recognize 두 벌은 함께 깔아 둔다.** 소켓은 둘 다 듣고 있고, 카드를 쓰는 것은 `/admin`에서 고른 인식기 쪽뿐이다. 본체끼리 `Conflicts=`로 묶여 있어 한쪽이 뜨면 다른 쪽이 내려간다 — 묶지 않으면 앞의 것이 마지막 요청 뒤 5분 동안 9060 XT 줄을 쥐고 있어, 인식기를 바꾼 직후의 요청이 거절된다.

**translate는 둘 중 하나만 enable한다.** 포트와 카드가 같고 32GB에 둘이 들어가지 않는다. 바꿀 때는 유닛과 `/admin`의 번역기를 함께 바꾼다.

```bash
# 기본 Gemma 4로 되돌리기. 그 뒤 /admin에서 translator를 llama.cpp로 고른다. 반대로 갈 때는 이름을 서로 바꾼다
systemctl disable llama.cpp-gemma-4-26b-a4b-manga-translate.service
systemctl enable --now llama.cpp-gemma-4-26B-A4B.service   # Conflicts=가 앞의 것을 내린다
```

번역 모델 후보는 [`translate-swap.sh`](translate-swap.sh)로 프로덕션 번역 유닛에 얹어 시험하고 되돌린다. 쓰는 법은 [translate-quality.md](../packages/scanlation-server/tools/translate-quality.md)의 「배포 서버에서 후보를 띄우는 법」.

**MI50 팬**은 세 조각이 다 있어야 동작한다. 하나라도 빠지면 보드 EC가 팬을 되찾아가 **CPU 온도로** 돌린다 — 카드가 시원해도 시끄럽고, 카드가 뜨거워도 안 돈다.

1. [`mi50-fan.example`](mi50-fan.example) → `/usr/local/sbin/mi50-fan`(755), [`mi50-fan.service.example`](mi50-fan.service.example) enable — junction 온도에 매핑한 커브. 유닛이 2번을 `Requires=`/`After=`로 건다
2. [`nct6687-load.service.example`](nct6687-load.service.example) enable — 부팅 초기엔 EC가 응답하지 않아 `systemd-modules-load`로는 **항상 실패**한다(`EC base I/O port unconfigured`). `/etc/modules-load.d/nct6687.conf`는 두지 말 것
3. `/etc/modprobe.d/nct6687.conf`에 `options nct6687 msi_fan_brute_force=1` — 없으면 EC가 1초 안에 `pwm4`를 덮어쓴다

커브 근거와 실측은 `mi50-fan.example` 머리 주석과 [cooling-mi50-fans.md](../packages/scanlation-server/tools/cooling-mi50-fans.md).

`nct6687`은 커널에 없는 out-of-tree 모듈([Fred78290/nct6687d](https://github.com/Fred78290/nct6687d))이라 **커널마다 빌드해야 한다.** 서버에서는 DKMS(`nct6687d/1`, 소스 `/usr/src/nct6687d-1`)에 올라 있어 새 커널을 깔면 저절로 빌드된다. 새 커널로 재부팅하기 전에 `dkms status`에서 그 커널이 `installed`인지 본다 — 없으면 1번이 `pwm4`를 못 찾고 EC가 팬을 가져간다. 무서명 모듈이라 Secure Boot는 꺼진 채여야 한다.

**lm-sensors `fancontrol`은 쓰지 않는다.** 시작할 때, 종료할 때, 온도를 한 번 못 읽을 때마다 팬을 최대(약 15,000 rpm)로 돌려놓고 나간다. `mi50-fan`은 어떤 경로로도 `MAXPWM`(74, 약 5,000 rpm)을 넘지 않고, 멈출 때 카드가 식어 있으면 최저 duty로 둔다.

**recognize는 온디맨드**다(socket activation): 유휴 5분에 프로세스가 내려가 VRAM을 놓고 카드가 D3cold까지 간다(amdgpu가 이 카드엔 BOCO 런타임 PM을 켠다). 콜드 스타트 ~2초. 세 유닛이 필요한 이유와 함정은 각 파일 주석과 [translate-ollama-gfx906.md](../packages/scanlation-server/tools/translate-ollama-gfx906.md)에 있다.

**translate는 상주**다. amdgpu가 그 카드(MI50)엔 런타임 PM을 안 켜므로(`control=on` — auto는 Vega20의 BACO를 대상에서 뺀다) VRAM을 놓아도 절전 이득이 없고, 첫 요청 재로드(~5초)만 붙는다. **`amdgpu.runpm=1`로 BACO를 강제하지 않는다** — 카드는 잠들지만(잠들 때 `psp gfx command UNLOAD_TA failed (0x117)`) 잠든 뒤 첫 요청에 서버 전체가 멈췄고(내장 그래픽 화면이 초록색으로 굳었다) 전원을 끊어야 살아났다(2026-10-08, 커널 6.12.0-233.el10). 자세한 근거는 [translate-ollama-gfx906.md](../packages/scanlation-server/tools/translate-ollama-gfx906.md) §최종 절전 상태.

## 9060 XT 줄 — 다른 GPU 작업과 겹치지 않게

9060 XT는 recognize 말고도 서버의 다른 도구(SoundKit의 ACE-Step, ComfyUI)가 함께 쓴다. 이 카드에는 컴퓨트 소비자를 한 번에 하나만 둔다 — 둘이 겹치면 컴퓨트 링이 멈춘다([TODO.md](../TODO.md)). 그래서 서버에는 카드를 여는 모든 프로세스가 서는 줄이 하나 있다(`gpu` 명령, flock 하나). recognize는 코드를 고치지 않고 **곁 유닛** `gpu-hold@llama.cpp-PaddleOCR-VL-For-Manga.service`가 대신 줄을 쥔다.

- **공용 줄이 먼저 깔려 있어야 한다** — `/usr/local/bin/gpu`, `/usr/local/lib/gpugate/`, 곁 유닛 틀 `/etc/systemd/system/gpu-hold@.service`, 상태 폴더 설정 `/etc/tmpfiles.d/gpu.conf`. 원본과 까는 법은 이 저장소가 아니라 MyLife 저장소의 `server/gpu/`다. 없이 drop-in만 걸면 곁 유닛이 뜨지 못해 recognize도 뜨지 않는다.
- **recognize는 기다리지 않는다.** 일괄 작업이 카드를 쥔 동안 들어온 요청은 연결이 바로 닫혀 실패하고, 그 페이지는 500이 된다. 거절될 때마다 저널에 `못 잡음 Scanlation 글자 인식 — 9060 XT 주인: …`이 남는다(`journalctl -t gpu`). 거절된 곁 유닛은 `failed`로 남고, 다음에 잡으면 풀린다.
- **translate는 줄에 서지 않는다.** 쪽 그림을 읽는 부분(비전 인코더)만 이 카드에 있고, 글자 인식과 쪽마다 0.3~1초 함께 돈다. 늘 떠 있어 줄에 세울 수 없으므로 「한 번에 하나」의 예외로 두고, 공용 줄도 이 유닛을 세지 않는다(`gpugate.py`의 `RESIDENT`). 카드가 멈추면 recognize의 watchdog이 둘 다 다시 띄운다. 예외를 걷으려면 translate 유닛에서 `--device Vulkan0 --mmproj-device Vulkan1`을 빼고 `GGML_VK_VISIBLE_DEVICES=1`로 둔다.
- **recognize가 떠 있으면 일괄 작업이 기다린다.** 곁 유닛은 서버가 떠 있는 동안(마지막 요청 5분 뒤까지) 줄을 쥐고, 서버가 유휴로 내려가면 같이 내려가 놓는다. 기다리는 쪽은 「Scanlation 글자 인식 — 요청이 끊기고 5분 뒤 내려간다」를 1분마다 찍는다.
- **llama-server가 죽어 `Restart=on-failure`로 다시 뜰 때는 곁 유닛도 다시 뜬다.** 그 사이(30초) 줄이 비므로, 기다리던 일괄 작업이 먼저 잡으면 recognize의 재시작은 거절된다.

drop-in 셋(서버·프록시·소켓)과 곁 유닛 파일의 까닭은 각 파일 주석에 있다. 같은 꼴의 더미 유닛(소켓 → 유휴 종료 프록시 → `StopWhenUnneeded` 서버)으로 시험했다(MyLife `server/gpu/test_hold.sh`): 카드가 바쁠 때 연결은 0초 만에 닫히고 거절된 시작은 연결마다 한 번이었다. 거절된 연결 25개를 잇달아 보내도 소켓이 살아 있었고, 일괄 작업이 끝난 뒤 첫 요청이 정상으로 돌았다. `FlushPending=no`이면 연결이 클라이언트 시간 제한까지 매달린 채 소켓이 쉬지 않고 다시 띄웠고, `TriggerLimitIntervalSec`을 기본값으로 두면 연결 25개에 소켓이 `trigger-limit-hit`로 꺼졌다.

**걸기.** 이미 떠 있는 recognize는 다음에 내려갈 때까지 줄 밖에서 도므로, 내려가 있을 때 건다(`systemctl is-active llama.cpp-PaddleOCR-VL-For-Manga.service`가 `inactive`). `daemon-reload`만 하므로 소켓은 멈추지 않는다.

```bash
test -x /usr/local/bin/gpu && test -f /etc/systemd/system/gpu-hold@.service   # 공용 줄
git -C /opt/Scanlation pull --ff-only
D=/opt/Scanlation/deploy
for u in llama.cpp-PaddleOCR-VL-For-Manga.service llama.cpp-PaddleOCR-VL-For-Manga-proxy.service \
         llama.cpp-PaddleOCR-VL-For-Manga.socket gpu-hold@llama.cpp-PaddleOCR-VL-For-Manga.service; do
  install -D -m 644 "$D/$u.d/gpu-hold.conf.example" "/etc/systemd/system/$u.d/gpu-hold.conf"
done
systemctl daemon-reload
systemctl show -p Requires llama.cpp-PaddleOCR-VL-For-Manga.service                      # gpu-hold@…가 보인다
systemctl show -p FlushPending,TriggerLimitIntervalUSec llama.cpp-PaddleOCR-VL-For-Manga.socket   # yes, 0
```

**되돌리기.** 파일을 지우고 다시 읽은 뒤 곁 유닛을 내린다. 그 순서면 곁 유닛을 내려도 recognize는 그대로 돈다(이미 `Requires=`가 빠졌다).

```bash
for u in llama.cpp-PaddleOCR-VL-For-Manga.service llama.cpp-PaddleOCR-VL-For-Manga-proxy.service \
         llama.cpp-PaddleOCR-VL-For-Manga.socket gpu-hold@llama.cpp-PaddleOCR-VL-For-Manga.service; do
  rm -f "/etc/systemd/system/$u.d/gpu-hold.conf"; rmdir --ignore-fail-on-non-empty "/etc/systemd/system/$u.d"
done
systemctl daemon-reload
systemctl stop gpu-hold@llama.cpp-PaddleOCR-VL-For-Manga.service; systemctl reset-failed gpu-hold@llama.cpp-PaddleOCR-VL-For-Manga.service
```

걸었는지는 `systemctl cat llama.cpp-PaddleOCR-VL-For-Manga.service`에 drop-in이 보이는지로 본다.

YomiFrame v2 한 벌도 같은 drop-in 넷을 쓴다 — 위 명령에서 이름의 `PaddleOCR-VL-For-Manga`를 `PaddleOCR-VL-1.8-manga-yomiframe-v2`로 바꾼다.

## 번역용 llama.cpp 빌드 — `/opt/llama/llama.cpp-encode-ahead`

translate 유닛은 [llama.cpp-encode-ahead.patch](llama.cpp-encode-ahead.patch)를 얹은 b12974(`72a780e6a`)를 쓴다. 고치지 않은 llama-server는 쪽 그림을 숫자로 바꾸는 동안 다른 쪽의 번역을 멈춘다. 패치는 그 일을 요청을 받은 스레드로 옮기고, 그림만 먼저 바꾸게 하는 `"encode_media": true`를 `/v1/chat/completions/input_tokens`에 더한다([translate-quality.md](../packages/scanlation-server/tools/translate-quality.md)의 「차례를 기다리는 쪽은 그림만 바꿔 둔다」).

```bash
# recognize가 쓰는 /opt/llama/llama.cpp의 worktree로 둔다
git -C /opt/llama/llama.cpp fetch && git -C /opt/llama/llama.cpp worktree add --detach /opt/llama/llama.cpp-encode-ahead 72a780e6a
cd /opt/llama/llama.cpp-encode-ahead && git apply /opt/Scanlation/deploy/llama.cpp-encode-ahead.patch
cmake -B build-vulkan -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build build-vulkan --target llama-server -j 12   # 3분쯤
```

- **고치지 않은 llama-server로도 돈다.** 플래그를 모르는 서버는 토큰만 세고, 번역할 때 그림을 함께 바꾼다.
- **새 판으로 올릴 때는** 패치가 그대로 얹히는지(`git apply --check`)부터 본다. 고치는 자리는 `tools/mtmd/mtmd.cpp`의 `mtmd_batch_encode`와 `tools/server/server-context.cpp`의 두 요청 처리부다.
- **동작을 보려면** 유닛에 `-lv 4`를 붙인다. `image encoded ahead … took`이 미리 바꾼 시각이고, 번역 요청에서는 1ms 안쪽이어야 한다.

## 모델 레이아웃 — `/opt/models` 한 뿌리

```
/opt/models/
├── hf/                       HF_HOME. `-hf`로 받는 것 전부 (translate)
│   └── hub/models--…
└── gguf/                     손으로 넣거나 변환한 GGUF
    ├── paddleocr-vl/         recognize 두 벌 (모델 + mmproj)
    ├── gemma-4-manga-translate/  translate, 만화용 Gemma 4 (모델 + mmproj + 초안 모델)
    └── qwen4/                translate 후보 (translate-swap.sh로 시험)
```

**한 뿌리로 두는 이유**: 백업 제외가 `/opt/models/**` 한 줄로 끝난다. 예전엔 `/opt/llama/hf-cache`·`/opt/llama/models`·`/root/.cache/huggingface`·`/opt/ollama/models`로 흩어져 있어서 timeshift 제외 목록이 실제 상태를 따라가지 못했다(모델이 스냅샷에 들어갔다).

**ollama를 되살린다면** `OLLAMA_MODELS=/opt/models/ollama`로 둔다 — ollama의 저장소는 content-addressed blob이라 GGUF 폴더를 가리킬 수 없어 자기 디렉토리가 필요하다.

## 백업(timeshift) 제외

모델·빌드·캐시는 전부 재생성 가능하므로 스냅샷에서 뺀다. **빼면 안 되는 건 `scanlation_data/_data/data/`** — `state.json`(=`/admin` 설정)과 sqlite 캐시가 거기 있고, 합쳐서 1MB 남짓이다.

```
/opt/models/**
/opt/llama/llama.cpp/**                                   # git clone + cmake로 재생성
/var/lib/docker/volumes/scanlation_plugins/**             # /admin 재설치로 복구
/var/lib/docker/volumes/scanlation_data/_data/hf/**
/var/lib/docker/volumes/scanlation_data/_data/models/**
/var/lib/docker/volumes/scanlation_data/_data/miopen/**
/var/lib/docker/volumes/scanlation_data/_data/torch-kernels/**
```
