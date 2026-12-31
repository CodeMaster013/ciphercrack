/* Minimal seccomp launcher: deny network syscalls with EPERM, then exec. */
#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>

#define DENY(nr) BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (nr), 0, 1), \
                 BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA))

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s PROG [ARGS...]\n", argv[0]); return 2; }
    struct sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (offsetof(struct seccomp_data, arch))),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_X86_64, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, (offsetof(struct seccomp_data, nr))),
        DENY(SYS_socket), DENY(SYS_connect), DENY(SYS_accept), DENY(SYS_accept4),
        DENY(SYS_bind), DENY(SYS_listen), DENY(SYS_sendto), DENY(SYS_recvfrom),
        DENY(SYS_sendmsg), DENY(SYS_recvmsg), DENY(SYS_sendmmsg), DENY(SYS_recvmmsg),
        DENY(SYS_socketpair), DENY(SYS_setsockopt), DENY(SYS_getsockopt),
        DENY(SYS_shutdown), DENY(SYS_getsockname), DENY(SYS_getpeername),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = { .len = (unsigned short)(sizeof(filter)/sizeof(filter[0])), .filter = filter };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) { perror("prctl(PR_SET_NO_NEW_PRIVS)"); return 1; }
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) { perror("prctl(PR_SET_SECCOMP)"); return 1; }
    execv(argv[1], &argv[1]);
    perror("execv");
    return 127;
}
