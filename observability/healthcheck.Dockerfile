ARG IMAGE

FROM busybox:1.37.0-musl AS busybox

FROM ${IMAGE}
COPY --from=busybox /bin/wget /bin/wget
