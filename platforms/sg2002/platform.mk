# Sophgo SG2002 / CV181x (RISC-V C906, musl). Implements hal/ on top of the vendor MPI
# (VI / ISP / VPSS / VENC) and the cviruntime TPU library.

CROSS ?= $(HOME)/lichee_tools/host-tools/gcc/riscv64-linux-musl-x86_64/bin/riscv64-unknown-linux-musl-
CC    := $(CROSS)gcc
CXX   := $(CROSS)g++
STRIP := $(CROSS)strip

# Vendor SDK checkout and the shared libraries copied from the board's /mnt/system.
SDK_ROOT       ?= /mnt/f/a0_Licheenano/02_SDK/LicheeRV-Nano-Build
VENDOR_LIB_DIR ?= $(HOME)/board_libs

ARCH_FLAGS := -mcpu=c906fdv -march=rv64imafdcv0p7xthead -mcmodel=medany -mabi=lp64d

PLATFORM_DIR := platforms/sg2002
MW_INC       := $(SDK_ROOT)/middleware/v2/include
ISP_INC      := $(SDK_ROOT)/middleware/v2/include/isp/sg200x

# Only platform sources see these include paths; app/ core/ common/ are built without them.
PLATFORM_INCS := -I$(PLATFORM_DIR)/tpu_inc \
	-I$(MW_INC) \
	-I$(MW_INC)/linux \
	-I$(ISP_INC) \
	-I$(SDK_ROOT)/middleware/v2/sample/common \
	-I$(SDK_ROOT)/middleware/v2/component/panel/sg200x \
	-I$(SDK_ROOT)/osdrv/interdrv/v2/include/common/uapi \
	-I$(SDK_ROOT)/osdrv/interdrv/v2/include/common/uapi/linux \
	-I$(SDK_ROOT)/osdrv/interdrv/v2/include/chip/mars/uapi

PLATFORM_SRCS := $(PLATFORM_DIR)/video.cpp \
	$(PLATFORM_DIR)/isp.cpp \
	$(PLATFORM_DIR)/npu.cpp \
	$(PLATFORM_DIR)/models.cpp

# The part of the platform that the offline detector tool (make ai_replay) needs.
PLATFORM_NPU_SRCS := $(PLATFORM_DIR)/npu.cpp $(PLATFORM_DIR)/models.cpp

# Vendor sample helpers (sensor / VI / VPSS / VENC bring-up), compiled from the SDK tree.
PLATFORM_SDK_C_DIR  := $(SDK_ROOT)/middleware/v2/sample/common
PLATFORM_SDK_C_SRCS := sample_common_sys.c \
	sample_common_vi.c \
	sample_common_isp.c \
	sample_common_vpss.c \
	sample_common_venc.c \
	sample_common_vo.c \
	sample_common_bin.c \
	sample_common_sensor.c \
	sample_common_platform.c \
	sample_common_region.c \
	sample_common_peripheral.c \
	loadbmp.c

PLATFORM_LDFLAGS := $(ARCH_FLAGS) \
	-L$(VENDOR_LIB_DIR) -Wl,-rpath,/mnt/system/usr/lib:/mnt/system/usr/lib/3rd:/usr/bin/lib -Wl,--allow-shlib-undefined \
	-lsys -lvpu -lvenc -lvdec -lisp -lisp_algo -lcvi_bin -lcvi_bin_isp -lae -laf -lawb \
	$(BOARD_SENSOR_LIBS) -lcvi_ive -lini -lcviruntime -lcvikernel -lcvimath -lcnpy -lz -latomic -lpthread -lm -ldl
