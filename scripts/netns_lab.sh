#!/usr/bin/env bash
# Network lab for the controlled-capture experiment.
#
#   [qp2s-client netns]          [qp2s-link netns]               [host: router + NAT]
#   Chromium -- qc0 ======== qm0  (impairment)  qm1 ======== qh0 -- NAT -- uplink
#              capture C                                      capture N
#
# The impairment (netem / tbf) sits only on the egress of qm0 (towards the client) and qm1
# (towards the host) inside the middle namespace, so the two capture points qc0 and qh0 never
# carry a qdisc and see packets on either side of the impaired link.
#
# Run as root from the repository root:
#   sudo bash scripts/netns_lab.sh up           create namespaces, links, routes, NAT, DNS
#   sudo bash scripts/netns_lab.sh set COND     apply a condition (BASE RTT20 RTT50 RTT100 RTT200
#                                               BW20 BW5 BW1 LOSS1 LOSS5 JIT5 JIT20)
#   sudo bash scripts/netns_lab.sh status       show addresses and qdiscs
#   sudo bash scripts/netns_lab.sh check        reach the internet from the client namespace, step by step
#   sudo bash scripts/netns_lab.sh diag         dump the firewall state when check fails
#   sudo bash scripts/netns_lab.sh down         remove everything this script added
#
# Host changes made by "up" and undone by "down": two network namespaces with their veth
# links, iptables FORWARD/NAT rules tagged with the comment "qp2s", and
# /etc/netns/qp2s-client/resolv.conf. Nothing else on the host is touched; the host's own
# interfaces and qdiscs are left as they are.
set -euo pipefail

NS_C=qp2s-client NS_L=qp2s-link
NET_C=10.77.1 NET_H=10.77.2 SUBNET=10.77.0.0/16
UPLINK=${UPLINK:-$(ip -4 route show default | awk '{for (i = 1; i < NF; i++) if ($i == "dev") {print $(i + 1); exit}}')}
ROUTER=$(ip -4 route show default | awk '{print $3; exit}')
# Non-DoH DNS resolvers for the client namespace. Override with DNS="x.x.x.x y.y.y.y".
# Defaults to non-loopback nameservers from /etc/resolv.conf, falling back to the LAN router.
# Well-known public resolvers (e.g., 8.8.8.8, 1.1.1.1) are avoided by default because Chrome
# auto-upgrades them to DNS-over-HTTPS (DoH), which would alter UDP/443 QUIC traffic.
DEFAULT_DNS=$(awk '/^nameserver[[:space:]]+/ && $2 !~ /^127\./ && $2 !~ /:/ {print $2}' /etc/resolv.conf 2>/dev/null | head -n 2 | paste -sd' ' -)
DNS=${DNS:-"${DEFAULT_DNS:-$ROUTER}"}
TAG=qp2s

[[ $(id -u) -eq 0 ]] || { echo "run as root (sudo)"; exit 1; }
inl() { ip netns exec "$NS_L" "$@"; }
inc() { ip netns exec "$NS_C" "$@"; }

fw() {  # fw add|del <iptables args...>: idempotent rule handling, every rule tagged with $TAG
  local op=$1; shift
  if [[ $op == add ]]; then
    iptables "${@/#-A/-C}" -m comment --comment "$TAG" 2>/dev/null || iptables "$@" -m comment --comment "$TAG"
  else
    while iptables "${@/#-A/-D}" -m comment --comment "$TAG" 2>/dev/null; do :; done
  fi
}

forward_chain() {  # Docker's FORWARD policy is DROP; its DOCKER-USER chain is consulted first
  if iptables -nL DOCKER-USER >/dev/null 2>&1; then echo DOCKER-USER; else echo FORWARD; fi
}

firewall() {  # firewall add|del
  local op=$1 chain
  chain=$(forward_chain)
  if [[ $op == add && $chain == FORWARD ]]; then
    iptables -C FORWARD -i qh0 -j ACCEPT -m comment --comment "$TAG" 2>/dev/null || iptables -I FORWARD 1 -i qh0 -j ACCEPT -m comment --comment "$TAG"
    iptables -C FORWARD -o qh0 -j ACCEPT -m comment --comment "$TAG" 2>/dev/null || iptables -I FORWARD 1 -o qh0 -j ACCEPT -m comment --comment "$TAG"
  elif [[ $op == add ]]; then
    iptables -C DOCKER-USER -i qh0 -j ACCEPT -m comment --comment "$TAG" 2>/dev/null || iptables -I DOCKER-USER 1 -i qh0 -j ACCEPT -m comment --comment "$TAG"
    iptables -C DOCKER-USER -o qh0 -j ACCEPT -m comment --comment "$TAG" 2>/dev/null || iptables -I DOCKER-USER 1 -o qh0 -j ACCEPT -m comment --comment "$TAG"
  else
    for c in FORWARD DOCKER-USER; do
      while iptables -D "$c" -i qh0 -j ACCEPT -m comment --comment "$TAG" 2>/dev/null; do :; done
      while iptables -D "$c" -o qh0 -j ACCEPT -m comment --comment "$TAG" 2>/dev/null; do :; done
    done
  fi
  fw "$op" -t nat -A POSTROUTING -s "$SUBNET" -o "$UPLINK" -j MASQUERADE
}

offloads_off() {  # no GRO/GSO/TSO: every captured datagram is one wire packet
  local ns=$1 dev=$2
  ip netns exec "$ns" ethtool -K "$dev" gro off gso off tso off >/dev/null 2>&1 || true
}

up() {
  [[ -n $UPLINK && -n $ROUTER ]] || { echo "could not find the default route"; exit 1; }
  [[ $(cat /proc/sys/net/ipv4/ip_forward) == 1 ]] || { echo "net.ipv4.ip_forward is 0 on the host; refusing to change it"; exit 1; }
  ip netns add "$NS_C"
  ip netns add "$NS_L"
  ip link add qc0 netns "$NS_C" type veth peer name qm0 netns "$NS_L"
  ip link add qh0 type veth peer name qm1 netns "$NS_L"
  inc ip addr add "$NET_C.2/24" dev qc0
  inl ip addr add "$NET_C.1/24" dev qm0
  inl ip addr add "$NET_H.2/24" dev qm1
  ip addr add "$NET_H.1/24" dev qh0
  for dev in lo qc0; do inc ip link set "$dev" up; done
  for dev in lo qm0 qm1; do inl ip link set "$dev" up; done
  ip link set qh0 up
  inc ip route add default via "$NET_C.1"
  inl ip route add default via "$NET_H.1"
  ip route add "$NET_C.0/24" via "$NET_H.2" dev qh0
  inl sysctl -qw net.ipv4.ip_forward=1
  for ns in "$NS_C" "$NS_L"; do
    ip netns exec "$ns" sysctl -qw net.ipv6.conf.all.disable_ipv6=1 net.ipv6.conf.default.disable_ipv6=1
  done
  offloads_off "$NS_C" qc0; offloads_off "$NS_L" qm0; offloads_off "$NS_L" qm1
  ethtool -K qh0 gro off gso off tso off >/dev/null 2>&1 || true
  firewall add
  mkdir -p "/etc/netns/$NS_C"
  write_resolv
  echo "lab up: uplink $UPLINK, router $ROUTER, DNS $DNS"
}

write_resolv() {
  local s
  for s in $DNS; do echo "nameserver $s"; done > "/etc/netns/$NS_C/resolv.conf"
}

down() {
  ip netns del "$NS_C" 2>/dev/null || true
  ip netns del "$NS_L" 2>/dev/null || true
  ip link del qh0 2>/dev/null || true
  firewall del
  rm -rf "/etc/netns/$NS_C"
  echo "lab down"
}

clear_qdiscs() {
  for dev in qm0 qm1; do inl tc qdisc del dev "$dev" root 2>/dev/null || true; done
}

set_cond() {
  local cond=$1 spec="" child=""
  case $cond in
    BASE) spec="" ;;
    RTT20|RTT50|RTT100|RTT200) spec="netem limit 100000 delay $(( ${cond#RTT} / 2 ))ms" ;;
    BW20|BW5|BW1) spec="tbf rate ${cond#BW}mbit burst 32kbit latency 100ms" ;;
    LOSS1|LOSS5) spec="netem limit 100000 loss ${cond#LOSS}%" ;;
    # "rate" makes netem schedule packets back to back, so jitter does not reorder them (checked in the pilot)
    JIT5|JIT20) spec="netem limit 100000 delay ${cond#JIT}ms ${cond#JIT}ms rate 10gbit" ;;
    # P1-2b compound simultaneous impairments (parent netem handle 1: -> child tbf handle 10:)
    COMP_4G)
      spec="netem limit 100000 delay 30ms 5ms loss 1% rate 10gbit"
      child="tbf rate 10mbit burst 32kbit latency 100ms"
      ;;
    COMP_CONG)
      spec="netem limit 100000 delay 50ms loss 2%"
      child="tbf rate 5mbit burst 32kbit latency 100ms"
      ;;
    COMP_POOR)
      spec="netem limit 100000 delay 75ms 10ms loss 3% rate 10gbit"
      child="tbf rate 2mbit burst 32kbit latency 150ms"
      ;;
    *) echo "unknown condition $cond"; exit 1 ;;
  esac
  clear_qdiscs
  if [[ -n $spec && -n $child ]]; then
    # shellcheck disable=SC2086
    for dev in qm0 qm1; do
      inl tc qdisc add dev "$dev" root handle 1: $spec
      inl tc qdisc add dev "$dev" parent 1:1 handle 10: $child
    done
  elif [[ -n $spec ]]; then
    # shellcheck disable=SC2086
    for dev in qm0 qm1; do inl tc qdisc add dev "$dev" root $spec; done
  fi
  echo "$cond: qm0 [$(inl tc qdisc show dev qm0 | tr '\n' ';' )] qm1 [$(inl tc qdisc show dev qm1 | tr '\n' ';')]"
}

status() {
  inc ip -br addr; inl ip -br addr; ip -br addr show qh0
  for dev in qm0 qm1; do echo "$dev: $(inl tc qdisc show dev "$dev" | head -1)"; done
  for dev in qc0; do echo "$dev (capture C): $(inc tc qdisc show dev "$dev" | head -1)"; done
  echo "qh0 (capture N): $(tc qdisc show dev qh0 | head -1)"
}

check() {  # step by step, so a failure shows where the path breaks
  local ok=1
  step() {  # step <label> <command...>
    local label=$1; shift
    if "$@" >/dev/null 2>&1; then echo "ok    $label"; else echo "FAIL  $label"; ok=0; fi
  }
  step "client -> link (ping $NET_C.1)"            inc ping -c 1 -W 2 "$NET_C.1"
  step "client -> host (ping $NET_H.1)"            inc ping -c 1 -W 2 "$NET_H.1"
  step "client -> router via NAT (ping $ROUTER)"   inc ping -c 1 -W 2 "$ROUTER"
  step "client -> internet by IP (ping 1.1.1.1)"   inc ping -c 1 -W 3 1.1.1.1
  step "DNS via $DNS (www.youtube.com)"            inc getent ahostsv4 www.youtube.com
  step "TCP 443 by IP (curl https://1.1.1.1)"      inc curl -4 -s -o /dev/null --max-time 8 https://1.1.1.1
  inc curl -4 -s -o /dev/null --max-time 10 \
    -w "https://www.google.com -> HTTP %{http_code} in %{time_total}s %{errormsg}\n" https://www.google.com || true
  (( ok )) || echo "something failed: run 'sudo bash scripts/netns_lab.sh diag' and send its output"
}

diag() {  # firewall state for the lab's traffic (no secrets; addresses and rule counters only)
  echo "== forward chain used: $(forward_chain)"
  echo "== iptables FORWARD (filter)"; iptables -L FORWARD -v -n --line-numbers | head -30
  iptables -nL DOCKER-USER >/dev/null 2>&1 && { echo "== DOCKER-USER"; iptables -L DOCKER-USER -v -n --line-numbers; }
  echo "== nat POSTROUTING"; iptables -t nat -L POSTROUTING -v -n --line-numbers | head -20
  echo "== ufw"; (ufw status verbose 2>/dev/null | head -12) || echo "no ufw"
  echo "== nft tables"; nft list tables 2>/dev/null
  echo "== nft chains on the forward hook"
  nft list ruleset 2>/dev/null | grep -B1 -A1 "hook forward" | grep -E "chain|hook" | head -20
  echo "== ip rules"; ip rule
  echo "== route to 1.1.1.1 from the lab"; ip route get 1.1.1.1 from "$NET_C.2" iif qh0 2>&1
}

case ${1:-} in
  up) up ;;
  down) down ;;
  set) set_cond "${2:?condition}" ;;
  status) status ;;
  check) check ;;
  diag) diag ;;
  dns) write_resolv; echo "client DNS: $DNS" ;;
  *) sed -n '2,25p' "$0"; exit 2 ;;
esac
