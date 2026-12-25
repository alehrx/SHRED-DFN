# On the microcontroller

The PC plays the cell: it sends current, voltage and temperature of a test trajectory, sample by sample, over the USB port, and a
Seeed Studio XIAO ESP32-S3 answers with the estimate and the time it took (Table 5 and Fig. 11c of the paper).

| File | |
|---|---|
| `firmware/shred.c` | the network in plain C, with staggered windows |
| `firmware/ldp.c`, `alg.c`, `algd.c` | the lithium deposition potential from the reconstructed fields; `alg*.c` are written by `ldp_export.py` |
| `firmware/link.c`, `firmware.ino` | serial protocol and sketch for the board |
| `podekf/` | the POD-EKF in plain C and its firmware; `podekf/gen/` is written by `podekf_export.py` and `podekf_board.py header` |
| `host.py`, `sweep.py`, `ldp_host.py` | run a trajectory on the board and compare with PyTorch; time against the stride K; with the LDP |
| `native/device.c` | the same C code as a PC program, in place of the board |

**Without the board** (needs gcc):

```
python hil/host.py OKane2022 --port native --where ram --stride 10
python hil/ldp_host.py OKane2022 --port native
python hil/podekf_board.py run --pc
```

**Network on the board** (needs PlatformIO). The models are sent by the PC, so the firmware is compiled once:

```
cd hil/firmware && pio run -e dual -t upload && cd ../..
python hil/sweep.py OKane2022 --port COM5                    # Table 5
python hil/ldp_host.py OKane2022 --port COM5 --stride 10
```

If the automatic reset of the upload fails, hold BOOT while plugging the board in.

**POD-EKF on the board**, in double precision:

```
python hil/podekf_board.py build
python hil/podekf_board.py flash --port COM5
python hil/podekf_board.py run --port COM5                   # Fig. 11c
```
