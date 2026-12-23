obj-m += ugds_bar1_helper.o
NVIDIA_SRC ?= $(firstword $(wildcard /usr/src/nvidia-*))
ccflags-y += -I$(NVIDIA_SRC)/nvidia -I$(src)/../include/ugds
KDIR := /lib/modules/$(shell uname -r)/build
NVKO := $(shell modinfo -n nvidia)

all: nvidia.symvers
	$(MAKE) -C $(KDIR) M=$(CURDIR) KBUILD_EXTRA_SYMBOLS=$(CURDIR)/nvidia.symvers modules

nvidia.symvers:
	nm $(NVKO) | awk '/__crc_nvidia_p2p_/ { sub(/__crc_/, "", $$3); printf "0x%s\t%s\t%s\tEXPORT_SYMBOL\t\n", substr($$1, length($$1)-7), $$3, "nvidia" }' > $@

clean:
	$(MAKE) -C $(KDIR) M=$(CURDIR) clean
	rm -f nvidia.symvers
