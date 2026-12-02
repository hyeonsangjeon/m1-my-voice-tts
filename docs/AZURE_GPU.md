# Azure GPU CI

## 권장 구조

GitHub Actions가 학습을 직접 수행하는 것이 아니라 다음 순서로 Azure GPU VM을 제어합니다.

1. GitHub-hosted job이 OIDC로 Azure에 로그인합니다.
2. 중지된 GPU VM을 시작합니다.
3. VM 부팅 시 GitHub self-hosted runner 서비스가 자동으로 시작됩니다.
4. `self-hosted`, `linux`, `x64`, `azure-gpu` 라벨을 요구하는 GPU job이 실행됩니다.
5. 성공·실패와 관계없이 마지막 job이 VM을 deallocate합니다.

GPU workflow는 `workflow_dispatch` 전용이며 push나 pull request로 자동 실행되지 않습니다.

## Azure 크기 선택

한국과 가까운 `Southeast Asia`에서 구독별 SKU와 quota를 먼저 확인합니다.

| 작업 | 시작 크기 | 여유 있는 크기 |
|---|---|---|
| Qwen3-TTS 0.6B SFT pilot | 24 GB VRAM | 48 GB |
| VoxCPM2 LoRA | 24 GB | 48 GB |
| Qwen3-TTS 1.7B full SFT | 48 GB fit test | 80–96 GB |
| VoxCPM2 full FT | 48 GB | 80–96 GB |

후보 VM:

- `Standard_NC24ads_A100_v4`: A100 80 GB. 할당 가능할 때 좋은 본 학습 선택지입니다.
- `Standard_NC40ads_H100_v5`: H100 NVL 94 GB. 신규 capacity의 안전한 대안입니다.
- NC RTX PRO 6000 Blackwell v6: 24/48/96 GB 분할 SKU가 있어 단계적으로 올리기 쉽습니다.

여러 GPU의 VRAM 합계는 FSDP/ZeRO 같은 sharding을 실제로 구성하지 않는 한 단일 GPU VRAM처럼 쓸 수 없습니다.

## GitHub 설정

Repository secrets:

- `AZURE_CLIENT_ID`
- `AZURE_TENANT_ID`
- `AZURE_SUBSCRIPTION_ID`

Repository variables:

- `AZURE_RESOURCE_GROUP`
- `AZURE_VM_NAME`

Microsoft Entra 애플리케이션 또는 user-assigned managed identity에 이 저장소용 federated credential을 만들고, VM 시작·조회·deallocate에 필요한 최소 RBAC만 부여합니다. 장기 client secret은 사용하지 않습니다.

VM에는 GitHub runner를 서비스로 설치하고 `azure-gpu` 라벨을 지정합니다. CUDA/NVIDIA 드라이버, Docker, 모델 캐시, Azure Blob 접근 권한도 VM 이미지나 bootstrap script로 고정해야 합니다.

## 비용·복구 원칙

- GPU workflow는 수동 승인 후 실행합니다.
- VM 내부 shutdown이 아니라 Azure의 `deallocate`를 사용합니다.
- Azure auto-shutdown을 이중 안전장치로 설정합니다.
- 체크포인트와 로그는 로컬 임시 디스크가 아니라 Blob Storage 또는 persistent managed disk에 주기적으로 저장합니다.
- Spot은 재시작 가능한 smoke test와 짧은 pilot에만 사용하고 최종 학습은 on-demand를 우선합니다.
- workflow 취소가 정리 job보다 먼저 전파될 수 있으므로 별도 예약 cleanup/예산 알림도 둡니다.

## 아직 필요한 값

- Azure subscription과 `Southeast Asia` quota
- 사용할 VM/SKU와 resource group 이름
- Blob container와 checkpoint 경로
- VM image 또는 bootstrap 방식
- GitHub runner 등록과 서비스 자동 시작 확인
