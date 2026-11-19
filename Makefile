# OpenDive camera firmware: one code base, many chips and boards.
#
#   make                      build the firmware for the default board
#   make BOARD=<board>        build for another board (the board names its chip)
#   make ai_replay            build the offline detector test tool (tools/ai_replay)
#   make clean
#
#   app/ core/ common/   chip-independent code, compiled WITHOUT any vendor include path
#   hal/                 the interfaces the core calls
#   platforms/<chip>/    hal/ implemented for one SoC, plus its toolchain and SDK settings
#   boards/<board>/      sensor, binary name and rootfs scripts of one carrier board

BOARD ?= licheerv_nano
include boards/$(BOARD)/board.mk
PLATFORM ?= $(BOARD_PLATFORM)
include platforms/$(PLATFORM)/platform.mk

# Objects go to /tmp (fast, and keeps the source tree clean); binaries to out/<board>/.
BUILD_DIR ?= /tmp/opendive_obj/$(BOARD)
OUT_DIR   ?= out/$(BOARD)
TARGET    := $(OUT_DIR)/$(TARGET_NAME)
REPLAY    := $(OUT_DIR)/ai_replay

OPT_FLAGS ?= -O2 -w
DEP_FLAGS := -MMD -MP
CORE_INCS := -I.

AI_LIB_SRCS := $(sort $(wildcard core/ai/*.cpp))
CORE_SRCS   := app/main.cpp $(sort $(wildcard common/*.cpp core/*.cpp core/*/*.cpp))
REPLAY_SRCS := tools/ai_replay/ai_replay.cpp $(AI_LIB_SRCS) $(PLATFORM_NPU_SRCS)

SDK_OBJS    := $(PLATFORM_SDK_C_SRCS:%.c=$(BUILD_DIR)/sdk/%.o)
OBJS        := $(CORE_SRCS:%.cpp=$(BUILD_DIR)/%.o) $(PLATFORM_SRCS:%.cpp=$(BUILD_DIR)/%.o) $(SDK_OBJS)
REPLAY_OBJS := $(REPLAY_SRCS:%.cpp=$(BUILD_DIR)/%.o)

.PHONY: all ai_replay clean
all: $(TARGET)
ai_replay: $(REPLAY)

# Platform sources: vendor headers and board defines are visible here and only here.
$(BUILD_DIR)/platforms/%.o: platforms/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(ARCH_FLAGS) $(OPT_FLAGS) -std=gnu++11 $(DEP_FLAGS) $(CORE_INCS) $(PLATFORM_INCS) $(BOARD_DEFS) -c $< -o $@

$(BUILD_DIR)/sdk/%.o: $(PLATFORM_SDK_C_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(ARCH_FLAGS) $(OPT_FLAGS) -std=gnu11 $(DEP_FLAGS) $(CORE_INCS) $(PLATFORM_INCS) $(BOARD_DEFS) -c $< -o $@

# Everything else is chip-independent.
$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(ARCH_FLAGS) $(OPT_FLAGS) -std=gnu++11 $(DEP_FLAGS) $(CORE_INCS) -c $< -o $@

$(TARGET): $(OBJS)
	@mkdir -p $(dir $@)
	$(CXX) -o $@ $(OBJS) $(PLATFORM_LDFLAGS)
	$(STRIP) $@

$(REPLAY): $(REPLAY_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) -o $@ $(REPLAY_OBJS) $(PLATFORM_LDFLAGS)
	$(STRIP) $@

clean:
	rm -rf $(BUILD_DIR) $(OUT_DIR)

-include $(OBJS:.o=.d) $(REPLAY_OBJS:.o=.d)
