Fix hydroelastic face-contact buffer overflows going unreported. A face that
found the buffer full undid its count, so the overflow check never fired; the
check now adds the dropped faces.
