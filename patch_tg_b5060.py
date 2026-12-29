from pathlib import Path

nvdev_p = Path.home() / "tg-strata-b5060/tinygrad/runtime/support/nv/nvdev.py"
ip_p = Path.home() / "tg-strata-b5060/tinygrad/runtime/support/nv/ip.py"

nvdev = nvdev_p.read_text()

# 1. Generalize NVUSBPCIDevice for RTX 3090 (0x220410DE) and RTX 5060 Ti (0x2d0410DE) + dynamic PCIe cap + stream_gsp_boot_fmc
old_usb = """class NVUSBPCIDevice(USBPCIDevice):
  def __init__(self, dev, pcibus):
    super().__init__("NV", dev, pcibus, controller_t=NVASM24Controller, gpu_bus=2)
    if (pci_id:=self.read_config(pci.PCI_VENDOR_ID, 4)) != 0x220410DE: raise RuntimeError(f"Expected RTX 3090, found PCI ID {pci_id:#010x}")
    self._gsp_args:dict[int, bytes] = {}

  def function_level_reset(self) -> None:
    cap = 0x78
    command = self.read_config(pci.PCI_COMMAND, 2)
    bars = [(off, self.read_config(off, 4)) for off in (0x10, 0x18, 0x1c, 0x20)]
    devctl = self.read_config(cap + pci.PCI_EXP_DEVCTL, 2)
    self.write_config_flush(pci.PCI_COMMAND, command & ~pci.PCI_COMMAND_MASTER, 2)
    self.write_config(cap + pci.PCI_EXP_DEVCTL, devctl | pci.PCI_EXP_DEVCTL_BCR_FLR, 2)
    time.sleep(0.1)
    for off, value in bars: self.write_config(off, value, 4)
    self.write_config(cap + pci.PCI_EXP_DEVCTL, devctl, 2)
    self.write_config_flush(pci.PCI_COMMAND, command, 2)"""

new_usb = """class NVUSBPCIDevice(USBPCIDevice):
  def __init__(self, dev, pcibus):
    super().__init__("NV", dev, pcibus, controller_t=NVASM24Controller, gpu_bus=2)
    pci_id = self.read_config(pci.PCI_VENDOR_ID, 4)
    if (pci_id & 0xffff) != 0x10DE: raise RuntimeError(f"Expected NVIDIA GPU, found PCI ID {pci_id:#010x}")
    self.pcie_cap = self._find_pcie_cap(self.gpu_bus)
    self.bridge_pcie_cap = self._find_pcie_cap(self.gpu_bus - 1)
    self._gsp_args:dict[int, bytes] = {}

  def _find_pcie_cap(self, bus:int) -> int:
    ptr = self.usb.pcie_cfg_req(0x34, bus=bus, size=1) & 0xFC
    for _ in range(48):
      if ptr == 0: break
      if self.usb.pcie_cfg_req(ptr, bus=bus, size=1) == 0x10: return ptr
      ptr = self.usb.pcie_cfg_req(ptr + 1, bus=bus, size=1) & 0xFC
    return 0x78 if bus == self.gpu_bus else 0x80

  def function_level_reset(self) -> None:
    cap = self.pcie_cap
    command = self.read_config(pci.PCI_COMMAND, 2)
    bars = [(off, self.read_config(off, 4)) for off in (0x10, 0x14, 0x18, 0x1c, 0x20)]
    devctl = self.read_config(cap + pci.PCI_EXP_DEVCTL, 2)
    self.write_config_flush(pci.PCI_COMMAND, command & ~pci.PCI_COMMAND_MASTER, 2)
    self.write_config(cap + pci.PCI_EXP_DEVCTL, devctl | pci.PCI_EXP_DEVCTL_BCR_FLR, 2)
    time.sleep(0.25)
    for off, value in bars: self.write_config(off, value, 4)
    self.write_config(cap + pci.PCI_EXP_DEVCTL, devctl, 2)
    self.write_config_flush(pci.PCI_COMMAND, command | pci.PCI_COMMAND_MASTER, 2)"""

assert old_usb in nvdev, "old_usb not found"
nvdev = nvdev.replace(old_usb, new_usb, 1)

old_retrain = """  def retrain_pcie(self, generation:int):
    for bus, cap in ((self.gpu_bus - 1, 0x80), (self.gpu_bus, 0x78)):
      ctl2 = self.usb.pcie_cfg_req(cap + 0x30, bus=bus, size=2)
      self.usb.pcie_cfg_req(cap + 0x30, bus=bus, value=(ctl2 & ~0xF) | generation, size=2)
      linkctl = self.usb.pcie_cfg_req(cap + 0x10, bus=bus, size=2)
      self.usb.pcie_cfg_req(cap + 0x10, bus=bus, value=linkctl & ~0x3, size=2)
    linkctl = self.usb.pcie_cfg_req(0x90, bus=self.gpu_bus - 1, size=2)
    self.usb.pcie_cfg_req(0x90, bus=self.gpu_bus - 1, value=linkctl | 0x20, size=2)
    time.sleep(0.1)"""

new_retrain = """  def retrain_pcie(self, generation:int):
    for bus, cap in ((self.gpu_bus - 1, self.bridge_pcie_cap), (self.gpu_bus, self.pcie_cap)):
      ctl2 = self.usb.pcie_cfg_req(cap + 0x30, bus=bus, size=2)
      self.usb.pcie_cfg_req(cap + 0x30, bus=bus, value=(ctl2 & ~0xF) | generation, size=2)
      linkctl = self.usb.pcie_cfg_req(cap + 0x10, bus=bus, size=2)
      self.usb.pcie_cfg_req(cap + 0x10, bus=bus, value=linkctl & ~0x3, size=2)
    linkctl = self.usb.pcie_cfg_req(self.bridge_pcie_cap + 0x10, bus=self.gpu_bus - 1, size=2)
    self.usb.pcie_cfg_req(self.bridge_pcie_cap + 0x10, bus=self.gpu_bus - 1, value=linkctl | 0x20, size=2)
    time.sleep(0.1)

  def stream_gsp_boot_fmc(self, image:bytes, launched_at:float, ms_per_mb:float=3.00):
    ring_pages, batch_pages = 64, 32
    ring_size, batch_size = ring_pages * 0x1000, batch_pages * 0x1000
    spb = batch_pages // 4
    val, hi = batch_size // 512, spb << 8
    cw, bw, pc = self.usb.usb.control_write, self.usb.usb.bulk_write, time.perf_counter
    cw(0xF2, value=ring_size // 512, index=0 | ((ring_pages // 4) << 8))
    bw(image[:ring_size])
    t0 = launched_at + 0.0017
    step = (batch_size / 1048576.0) * (ms_per_mb / 1000.0)
    chunks = [image[off:off+batch_size].ljust(batch_size, b"\\x00") for off in range(ring_size, len(image), batch_size)]
    for i, c in enumerate(chunks):
      dl = t0 + i * step
      if i == 0:
        while pc() < dl: pass
      slot = (i & 1) * spb
      cw(0xF2, value=val, index=slot | hi)
      while pc() < dl: pass
      bw(c)
    t_restore = pc() + 0.015
    while pc() < t_restore: pass
    self.usb.scsi_write(bytes(self.gsp_queues._mirror))
    for offset, page in self._gsp_args.items(): self.usb.write(0xB800 + offset, page)"""

assert old_retrain in nvdev, "old_retrain not found"
nvdev = nvdev.replace(old_retrain, new_retrain, 1)

old_fini = """    self.gsp.fini_hw()
    cast(NV_FLCN, self.flcn).shutdown_booter()"""
new_fini = """    self.gsp.fini_hw()
    if self.fmc_boot: cast(NVUSBPCIDevice, self.pci_dev).function_level_reset()
    else: cast(NV_FLCN, self.flcn).shutdown_booter()"""
assert old_fini in nvdev, "old_fini not found"
nvdev = nvdev.replace(old_fini, new_fini, 1)

nvdev_p.write_text(nvdev)
print("Patched nvdev.py OK")

# 2. Patch ip.py: 570.190 for GB202/fmc_boot + USB FMC streaming boot!
ip = ip_p.read_text()

ip = ip.replace(
  "from tinygrad.helpers import lo32, hi32, DEBUG, round_up, round_down, fetch_fw, wait_cond, ceildiv",
  "from tinygrad.helpers import lo32, hi32, DEBUG, round_up, round_down, fetch, fetch_fw, wait_cond, ceildiv",
  1
)

old_cot = """class NV_FLCN_COT(NV_IP):
  def wait_for_reset(self):
    self.nvdev.include("dev_therm", "gb202")
    wait_cond(lambda _: self.nvdev.NV_THERM_I2CS_SCRATCH.read() == 0xff, "waiting for reset")

  def init_sw(self):
    self.nvdev.include("dev_gsp", "ga102")
    self.nvdev.include("dev_falcon_v4", "gh100")
    self.nvdev.include("dev_vm", "gh100")
    self.nvdev.include("dev_fsp_pri", "gh100")
    self.nvdev.include("dev_bus", "tu102")

    self.fmc_boot_args_view, _, fmc_boot_addrs = self.nvdev._alloc_boot_mem(ctypes.sizeof(nv.GSP_FMC_BOOT_PARAMS),
      data=bytes(nv.GSP_FMC_BOOT_PARAMS()))
    self.fmc_boot_args_sysmem = fmc_boot_addrs[0]
    self.init_fmc_image()

  def init_fmc_image(self):
    _, sections, _ = elf_loader(fetch_fw(f"nvidia/{self.nvdev.fw_name}/gsp", "fmc-570.144.bin",
                                         "cb59a35c1d4bd1274d7267fd10243c29f843ff41c851b9cbd59f5af2ddd7fece"))
    def _section(s): return next((sh.content for sh in sections if sh.name == s))
    self.fmc_booter_image, self.fmc_booter_hash = _section("image"), memoryview(_section("hash")).cast(I)
    self.fmc_booter_sig, self.fmc_booter_pkey = memoryview(_section("signature")).cast(I), memoryview(_section("publickey") + b"\\x00" * 3).cast(I)
    _, _, fmc_booter_addrs = self.nvdev._alloc_boot_mem(len(self.fmc_booter_image), data=self.fmc_booter_image)
    self.fmc_booter_bar1 = fmc_booter_addrs[0]

  def init_hw(self):
    self.falcon = 0x00110000

    boot_args = nv.GSP_ACR_BOOT_GSP_RM_PARAMS(gspRmDescOffset=self.nvdev.gsp.wpr_meta_sysmem,
      gspRmDescSize=ctypes.sizeof(nv.GspFwWprMeta), target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM, bIsGspRmBoot=True)
    rm_args = nv.GSP_RM_PARAMS(bootArgsOffset=self.nvdev.gsp.libos_args_sysmem, target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM)
    self.fmc_boot_args_view[:ctypes.sizeof(nv.GSP_FMC_BOOT_PARAMS)] = bytes(nv.GSP_FMC_BOOT_PARAMS(bootGspRmParams=boot_args, gspRmParams=rm_args))

    cot_payload = nv.NVDM_PAYLOAD_COT(version=0x2, size=ctypes.sizeof(nv.NVDM_PAYLOAD_COT), frtsVidmemOffset=0x1c00000, frtsVidmemSize=0x100000,
      gspBootArgsSysmemOffset=self.fmc_boot_args_sysmem, gspFmcSysmemOffset=self.fmc_booter_bar1)
    for i,x in enumerate(self.fmc_booter_hash): cot_payload.hash384[i] = x
    for i,x in enumerate(self.fmc_booter_sig): cot_payload.signature[i] = x
    for i,x in enumerate(self.fmc_booter_pkey): cot_payload.publicKey[i] = x

    self.kfsp_send_msg(nv.NVDM_TYPE_COT, bytes(cot_payload))
    wait_cond(lambda: self.nvdev.NV_PFALCON_FALCON_HWCFG2.with_base(self.falcon).read_bitfields()[riscv_br_priv_lockdown], value=0)"""

new_cot = """class NV_FLCN_COT(NV_IP):
  FW570_190 = "https://github.com/tinygrad/open-gpu-kernel-modules/releases/download/firmware-570.190"
  def wait_for_reset(self):
    self.nvdev.include("dev_therm", "gb202")
    wait_cond(lambda _: self.nvdev.NV_THERM_I2CS_SCRATCH.read() == 0xff, "waiting for reset")

  def init_sw(self):
    self.nvdev.include("dev_gsp", "ga102")
    self.nvdev.include("dev_falcon_v4", "gh100")
    self.nvdev.include("dev_vm", "gh100")
    self.nvdev.include("dev_fsp_pri", "gh100")
    self.nvdev.include("dev_bus", "tu102")

    if self.nvdev.is_usb:
      self.fmc_boot_args_sysmem = 0x27D000
    else:
      self.fmc_boot_args_view, _, fmc_boot_addrs = self.nvdev._alloc_boot_mem(ctypes.sizeof(nv.GSP_FMC_BOOT_PARAMS),
        data=bytes(nv.GSP_FMC_BOOT_PARAMS()))
      self.fmc_boot_args_sysmem = fmc_boot_addrs[0]
    self.init_fmc_image()

  def init_fmc_image(self):
    fmc_blob = fetch(f"{self.FW570_190}/{self.nvdev.fw_name}-fmc-570.190.bin", subdir="fw",
                     sha256="e0950cdd16fe7045adbce11543f5b6d13146fca89e78158a9ab07d28dcbe576a").read_bytes()
    _, sections, _ = elf_loader(fmc_blob)
    def _section(s): return next((sh.content for sh in sections if sh.name == s))
    self.fmc_booter_image, self.fmc_booter_hash = _section("image"), memoryview(_section("hash")).cast(I)
    self.fmc_booter_sig, self.fmc_booter_pkey = memoryview(_section("signature")).cast(I), memoryview(_section("publickey") + b"\\x00" * 3).cast(I)
    if self.nvdev.is_usb:
      self.fmc_booter_bar1 = 0x200000
    else:
      _, _, fmc_booter_addrs = self.nvdev._alloc_boot_mem(len(self.fmc_booter_image), data=self.fmc_booter_image)
      self.fmc_booter_bar1 = fmc_booter_addrs[0]

  def init_hw(self):
    self.falcon = 0x00110000

    boot_args = nv.GSP_ACR_BOOT_GSP_RM_PARAMS(gspRmDescOffset=self.nvdev.gsp.wpr_meta_sysmem,
      gspRmDescSize=ctypes.sizeof(nv.GspFwWprMeta), target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM, bIsGspRmBoot=True)
    rm_args = nv.GSP_RM_PARAMS(bootArgsOffset=self.nvdev.gsp.libos_args_sysmem, target=nv.GSP_DMA_TARGET_COHERENT_SYSTEM)
    fmc_params = bytes(nv.GSP_FMC_BOOT_PARAMS(bootGspRmParams=boot_args, gspRmParams=rm_args))

    cot_payload = nv.NVDM_PAYLOAD_COT(version=0x2, size=ctypes.sizeof(nv.NVDM_PAYLOAD_COT), frtsVidmemOffset=0x1c00000, frtsVidmemSize=0x100000,
      gspBootArgsSysmemOffset=self.fmc_boot_args_sysmem, gspFmcSysmemOffset=self.fmc_booter_bar1)
    for i,x in enumerate(self.fmc_booter_hash): cot_payload.hash384[i] = x
    for i,x in enumerate(self.fmc_booter_sig): cot_payload.signature[i] = x
    for i,x in enumerate(self.fmc_booter_pkey): cot_payload.publicKey[i] = x

    if not self.nvdev.is_usb:
      self.fmc_boot_args_view[:len(fmc_params)] = fmc_params
      self.kfsp_send_msg(nv.NVDM_TYPE_COT, bytes(cot_payload))
      wait_cond(lambda: self.nvdev.NV_PFALCON_FALCON_HWCFG2.with_base(self.falcon).read_bitfields()[riscv_br_priv_lockdown], value=0)
      return

    sram = bytearray(self.nvdev.gsp._boot_sram)
    sram[0x7D000:0x7D000+len(fmc_params)] = fmc_params
    sram_bytes = bytes(sram)
    for attempt, rate in enumerate([3.00, 3.00, 3.10, 2.90]):
      if attempt > 0:
        self.nvdev._recover_stale_wpr()
      self.nvdev.pci_dev.retrain_pcie(1)
      self.nvdev.pci_dev.usb.scsi_write(sram_bytes, slot_start=0)
      t_fsp = self.kfsp_send_msg(nv.NVDM_TYPE_COT, bytes(cot_payload))
      self.nvdev.pci_dev.stream_gsp_boot_fmc(self.nvdev.gsp.gsp_image, t_fsp, ms_per_mb=rate)
      tp = time.perf_counter()
      while time.perf_counter() - tp < 2.0:
        if self.nvdev.NV_PFALCON_FALCON_HWCFG2.with_base(self.falcon).read_bitfields()[riscv_br_priv_lockdown] == 0:
          self.nvdev.pci_dev.retrain_pcie(3)
          return
        m0 = self.nvdev.NV_PFALCON_FALCON_MAILBOX0.with_base(self.falcon).read()
        if m0 not in (0, 0xbadf4100):
          if DEBUG >= 1: print(f"fmc usb boot retry {attempt} rate={rate} MBX0={m0:#x}", flush=True)
          break
        time.sleep(0.005)
    raise RuntimeError("Blackwell USB GSP-FMC boot failed after retries")"""

assert old_cot in ip, "old_cot not found"
ip = ip.replace(old_cot, new_cot, 1)

old_kfsp_end = """    self.nvdev.NV_PFSP_EMEMC[0].write(offs=0, blk=0, aincw=0, aincr=1)
    self.nvdev.NV_PFSP_MSGQ_TAIL[0].write(self.nvdev.NV_PFSP_MSGQ_HEAD[0].read())"""
new_kfsp_end = """    t_reply = time.perf_counter()
    self.nvdev.NV_PFSP_EMEMC[0].write(offs=0, blk=0, aincw=0, aincr=1)
    self.nvdev.NV_PFSP_MSGQ_TAIL[0].write(self.nvdev.NV_PFSP_MSGQ_HEAD[0].read())
    return t_reply"""
assert old_kfsp_end in ip, "old_kfsp_end not found"
ip = ip.replace(old_kfsp_end, new_kfsp_end, 1)

old_gsp_img = """  def init_gsp_image(self):
    _, sections, _ = elf_loader(fetch_fw("nvidia/ga102/gsp", "gsp-570.144.bin", "a8c3ebeed280323aedb51c061f321e73379cce7a9ae643a33dd03915df027f7f"))"""
new_gsp_img = """  def init_gsp_image(self):
    if self.nvdev.fmc_boot:
      gsp_blob = fetch(f"{NV_FLCN_COT.FW570_190}/ga102-gsp-570.190.bin", subdir="fw",
                       sha256="eb92d12eef04eafac12e31f50ebef097aa236cb389ac651496f8f12e38d1aadd").read_bytes()
    else:
      gsp_blob = fetch_fw("nvidia/ga102/gsp", "gsp-570.144.bin", "a8c3ebeed280323aedb51c061f321e73379cce7a9ae643a33dd03915df027f7f")
    _, sections, _ = elf_loader(gsp_blob)"""
assert old_gsp_img in ip, "old_gsp_img not found"
ip = ip.replace(old_gsp_img, new_gsp_img, 1)

old_bl = """  def init_boot_binary_image(self):
    sha = {"ga102":"82428f532240727e95bb3083fbaaba9b2cc7b937314323f2d546ce7245f27fad",
           "ad102":"65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8",
           "gb202":"d40b48e431d1707dc77af3605db358ed7a32ebfc2830eb74de2eddb4d3025071"}[self.nvdev.fw_name]
    h = nv.struct_nvfw_bin_hdr.from_buffer_copy(b:=fetch_fw(f"nvidia/{self.nvdev.fw_name}/gsp", "bootloader-570.144.bin", sha))
    self.booter_image, self.booter_desc = b[h.data_offset:h.data_offset+h.data_size], nv.RM_RISCV_UCODE_DESC.from_buffer_copy(b, h.header_offset)
    _, _, booter_addrs = self.nvdev._alloc_boot_mem(len(self.booter_image), data=self.booter_image)
    self.booter_bar1 = booter_addrs[0]"""

new_bl = """  def init_boot_binary_image(self):
    if self.nvdev.fmc_boot:
      b = fetch(f"{NV_FLCN_COT.FW570_190}/{self.nvdev.fw_name}-bootloader-570.190.bin", subdir="fw",
                sha256="e5e505fb453bcd618a4966464aa601e97a1ced2b1d450cab5bcb69e4043dc7f2").read_bytes()
    else:
      sha = {"ga102":"82428f532240727e95bb3083fbaaba9b2cc7b937314323f2d546ce7245f27fad",
             "ad102":"65ab2e6b6e0fca95365c4deac79a34582abcfeb15b6ae234138f22e7183118a8"}[self.nvdev.fw_name]
      b = fetch_fw(f"nvidia/{self.nvdev.fw_name}/gsp", "bootloader-570.144.bin", sha)
    h = nv.struct_nvfw_bin_hdr.from_buffer_copy(b)
    self.booter_image, self.booter_desc = b[h.data_offset:h.data_offset+h.data_size], nv.RM_RISCV_UCODE_DESC.from_buffer_copy(b, h.header_offset)
    if self.nvdev.is_usb:
      self.booter_bar1 = 0x240000 if self.nvdev.fmc_boot else 0x202000
      return
    _, _, booter_addrs = self.nvdev._alloc_boot_mem(len(self.booter_image), data=self.booter_image)
    self.booter_bar1 = booter_addrs[0]"""

assert old_bl in ip, "old_bl not found"
ip = ip.replace(old_bl, new_bl, 1)

old_sram_wpr = """  def _build_sram_wpr(self, meta:nv.GspFwWprMeta) -> bytes:
    page_size, sram_size = 0x1000, 0x80000"""

new_sram_wpr = """  def _build_sram_wpr(self, meta:nv.GspFwWprMeta) -> bytes:
    page_size, sram_size = 0x1000, 0x80000
    if self.nvdev.fmc_boot:
      sram = bytearray(sram_size)
      sram[0:len(self.nvdev.flcn.fmc_booter_image)] = self.nvdev.flcn.fmc_booter_image
      sram[0x40000:0x40000+len(self.booter_image)] = self.booter_image
      sram[0x79000:0x79000+len(self.gsp_signature)] = self.gsp_signature
      npages = [0, 0, 0, round_up(len(self.gsp_image), page_size) // page_size]
      for i in range(3, 0, -1): npages[i-1] = ((npages[i] - 1) >> (nv.LIBOS_MEMORY_REGION_RADIX_PAGE_LOG2 - 3)) + 1
      struct.pack_into("<Q", sram, 0x7A000, 0x27B000)
      for i in range(npages[2]): struct.pack_into("<Q", sram, 0x7B000 + i*8, 0x27C000)
      for i in range(512): struct.pack_into("<Q", sram, 0x7C000 + i*8, 0x200000 + (i % 64) * 0x1000)
      meta.sysmemAddrOfBootloader, meta.sysmemAddrOfSignature, meta.sysmemAddrOfRadix3Elf = 0x240000, 0x279000, 0x27A000
      sram[0x78000:0x78000+ctypes.sizeof(type(meta))] = bytes(meta)
      return bytes(sram)"""

assert old_sram_wpr in ip, "old_sram_wpr not found"
ip = ip.replace(old_sram_wpr, new_sram_wpr, 1)

old_wpr_set = """    if sram_boot:
      self._boot_sram, self.wpr_meta_sysmem = self._build_sram_wpr(m), 0x200000"""
new_wpr_set = """    if sram_boot:
      self._boot_sram, self.wpr_meta_sysmem = self._build_sram_wpr(m), (0x278000 if self.nvdev.fmc_boot else 0x200000)"""
assert old_wpr_set in ip, "old_wpr_set not found"
ip = ip.replace(old_wpr_set, new_wpr_set, 1)

ip_p.write_text(ip)
print("Patched ip.py OK")
