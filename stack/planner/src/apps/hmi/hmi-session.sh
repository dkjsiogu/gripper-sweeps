#!/usr/bin/env bash
# 屏幕界面的启动脚本: 开机进桌面后由自启动项 (~/.config/autostart/vision-hmi.desktop, jetson/setup_hmi.sh 装的) 运行。
# 关掉屏保和熄屏, 然后一直开着三个程序 (哪个退出了 3 秒后再开):
#   - bin/picker --watch          相机: 两路相机只有它开, 画面写到状态板, 别的程序要帧跟它借 (tools/vision_watch.py)
#   - tools/pull_run.py --standby 拉回常驻 (自动运行模式): 一直认、一直规划、把识别画到屏幕上, 只有它碰下位机。
#                                  生命周期见 pull_run.py 的 daemon():
#                                    待命 --开始--> 拉 --> 回起点角、松储物盒 --> 待命
#                                    任何时候 --重置--> 在拉就 STOP --> 清格子表、没标定就 CALIB、回起点角、松储物盒 --> 待命
#   - bin/hmi --no-live-cam       屏幕: 开始键写 /tmp/pull_run/go, 重置键给拉回常驻发 SIGINT, 状态看 /tmp/pull_run/state。
#                                  正常退出 (按了 q) 或者桌面没了就不再开, 另外两个也一起关掉
# (不再同时启动 tools/ident_watch.py: 拉回常驻待命时就在画识别, 两个一起跑只会抢 GPU、抢屏幕)
# 日志: $XDG_RUNTIME_DIR/vision-hmi.log, vision-watch.log, vision-pull.log (重启后清空)
set -u
export TZ="${TZ:-Asia/Shanghai}"
cd "$(dirname "$(readlink -f "$0")")/.."
log="${XDG_RUNTIME_DIR:-/tmp}/vision-hmi.log"
wlog="${XDG_RUNTIME_DIR:-/tmp}/vision-watch.log"
plog="${XDG_RUNTIME_DIR:-/tmp}/vision-pull.log"
xset s off -dpms 2>/dev/null || true

(
  while true; do
    echo "$(date '+%F %T') 启动常驻视觉 picker --watch" >>"$wlog"
    ./bin/picker --watch >>"$wlog" 2>&1
    code=$?
    echo "$(date '+%F %T') 常驻视觉退出码 $code, 3 秒后再开" >>"$wlog"
    sleep 3
  done
) &
watch_loop=$!

(
  sleep 5  # 等相机先开
  while true; do
    # 分拣常驻: state/runner 里写 grab_run (夹爪版) 或 pull_run (拉回版, 默认)
    runner=pull_run
    [ -r state/runner ] && [ "$(tr -d '[:space:]' <state/runner)" = grab_run ] && runner=grab_run
    echo "$(date '+%F %T') 启动分拣常驻 $runner --standby" >>"$plog"
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u "tools/$runner.py" --standby >>"$plog" 2>&1
    code=$?
    echo "$(date '+%F %T') 拉回常驻退出码 $code, 3 秒后再开" >>"$plog"
    sleep 3
  done
) &
pull_loop=$!

stop_all() {
  pkill -INT -P "$watch_loop" -x picker 2>/dev/null  # 让它自己关相机、标记退出
  kill "$watch_loop" 2>/dev/null
  pkill -TERM -P "$pull_loop" -x python3 2>/dev/null
  kill "$pull_loop" 2>/dev/null
}
trap stop_all EXIT

while true; do
  echo "$(date '+%F %T') 启动 hmi $*" >>"$log"
  ./bin/hmi --no-live-cam "$@" >>"$log" 2>&1
  code=$?
  if [ "$code" -eq 0 ]; then
    echo "$(date '+%F %T') hmi 正常退出" >>"$log"
    exit 0
  fi
  echo "$(date '+%F %T') hmi 退出码 $code, 3 秒后重启" >>"$log"
  sleep 3
  if ! xset q >/dev/null 2>&1; then  # 桌面没了 (注销、X 停了): 不再开
    echo "$(date '+%F %T') 连不上显示 ${DISPLAY:-}, 不再重启" >>"$log"
    exit 0
  fi
done
