#!/bin/sh
MAC_SUFFIX=$(cat /sys/class/net/wlan0/address | tr -d ':' | tail -c 7)
SSID="opendive_ap_${MAC_SUFFIX}"
killall -9 wpa_supplicant udhcpc hostapd dnsmasq lichee_cam_rtsp 2>/dev/null
sleep 1
cat > /tmp/ap_hostapd.conf << EOH
interface=wlan0
driver=nl80211
ssid=${SSID}
hw_mode=g
channel=6
wmm_enabled=1
auth_algs=1
wpa=2
wpa_passphrase=12345678
wpa_key_mgmt=WPA-PSK
rsn_pairwise=CCMP
EOH
cat > /tmp/ap_dnsmasq.conf << EOD
interface=wlan0
bind-interfaces
dhcp-range=192.168.88.10,192.168.88.50,12h
dhcp-option=3,192.168.88.1
EOD
ifconfig wlan0 192.168.88.1 netmask 255.255.255.0 up
hostapd -B /tmp/ap_hostapd.conf
dnsmasq -C /tmp/ap_dnsmasq.conf
(
  while true; do
    /root/lichee_cam_rtsp 1280 720 8554 1500 > /tmp/rtsp_c.log 2>&1
    sleep 2
  done
) </dev/null >/dev/null 2>&1 &
echo "AP READY: SSID=${SSID} PASS=12345678 IP=192.168.88.1"
