FROM --platform=linux/amd64 {image}
WORKDIR /testbed
COPY scrub.sh /tmp/scrub.sh
RUN bash /tmp/scrub.sh && rm /tmp/scrub.sh
