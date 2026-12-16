; MASM leaf kernels for specnu (ml64, Windows x64 ABI). The C++ twins are in kernels.cpp and
; kernels.h describes the arguments. Both kernels save the nonvolatile xmm registers they use
; in a PROC FRAME prologue, so exceptions and profilers can unwind through them.

.const
one     real8 1.0

.code

SAVE_XMM MACRO bytes, last                  ; sub rsp and save xmm6..last
    sub     rsp, bytes
    .allocstack bytes
    r = 6
    REPEAT last - 5
        SAVE_ONE %r, %((r - 6) * 16)
        r = r + 1
    ENDM
    .endprolog
ENDM
SAVE_ONE MACRO reg, offs
    vmovaps [rsp + offs], xmm&reg
    .savexmm128 xmm&reg, offs
ENDM
RESTORE_XMM MACRO bytes, last
    vzeroupper
    r = 6
    REPEAT last - 5
        LOAD_ONE %r, %((r - 6) * 16)
        r = r + 1
    ENDM
    add     rsp, bytes
ENDM
LOAD_ONE MACRO reg, offs
    vmovaps xmm&reg, [rsp + offs]
ENDM

; One line on 16 nodes. Four reciprocals share a single division (the divider is the
; bottleneck otherwise): invert the product of the four denominators and multiply back.
;   rcx x[16]   rdx f   r8 w   r9 count   r10 coef   r11 acc[16]
FAR_KERNEL MACRO name, degree
name PROC FRAME
    SAVE_XMM 168, 15
    mov     r10, [rsp + 168 + 40]
    mov     r11, [rsp + 168 + 48]
    vmovapd ymm0, [r11]
    vmovapd ymm1, [r11 + 32]
    vmovapd ymm2, [r11 + 64]
    vmovapd ymm3, [r11 + 96]
    vbroadcastsd ymm14, one
    vmovapd ymm15, [r10]
    lea     rdx, [rdx + r9 * 8]
    lea     r8, [r8 + r9 * 8]
    neg     r9
    jz      finish
    align 16
next_line:
    vbroadcastsd ymm4, qword ptr [rdx + r9 * 8]
    vbroadcastsd ymm5, qword ptr [r8 + r9 * 8]
    vsubpd  ymm6, ymm4, [rcx]
    vsubpd  ymm7, ymm4, [rcx + 32]
    vsubpd  ymm8, ymm4, [rcx + 64]
    vsubpd  ymm9, ymm4, [rcx + 96]
    vfmadd213pd ymm6, ymm6, ymm15           ; d0..d3 = (f - x)^2 + g2
    vfmadd213pd ymm7, ymm7, ymm15
    vfmadd213pd ymm8, ymm8, ymm15
    vfmadd213pd ymm9, ymm9, ymm15
    vmulpd  ymm10, ymm6, ymm7               ; d0 d1
    vmulpd  ymm11, ymm8, ymm9               ; d2 d3
    vmulpd  ymm12, ymm10, ymm11
    vdivpd  ymm12, ymm14, ymm12
    vmulpd  ymm11, ymm11, ymm12             ; 1 / (d0 d1)
    vmulpd  ymm10, ymm10, ymm12             ; 1 / (d2 d3)
    vmulpd  ymm12, ymm11, ymm7              ; u0
    vmulpd  ymm7, ymm11, ymm6               ; u1
    vmulpd  ymm6, ymm10, ymm9               ; u2
    vmulpd  ymm9, ymm10, ymm8               ; u3
IF degree EQ 0
    vmulpd  ymm5, ymm5, [r10 + 32]
    vfmadd231pd ymm0, ymm12, ymm5
    vfmadd231pd ymm1, ymm7, ymm5
    vfmadd231pd ymm2, ymm6, ymm5
    vfmadd231pd ymm3, ymm9, ymm5
ELSE
    vmovapd ymm8, [r10 + 32 + 32 * degree]
    vmovapd ymm10, ymm8
    vmovapd ymm11, ymm8
    vmovapd ymm13, ymm8
    k = degree - 1
    REPEAT degree
        vfmadd213pd ymm8, ymm12, [r10 + 32 + 32 * k]
        vfmadd213pd ymm10, ymm7, [r10 + 32 + 32 * k]
        vfmadd213pd ymm11, ymm6, [r10 + 32 + 32 * k]
        vfmadd213pd ymm13, ymm9, [r10 + 32 + 32 * k]
        k = k - 1
    ENDM
    vmulpd  ymm8, ymm8, ymm12
    vmulpd  ymm10, ymm10, ymm7
    vmulpd  ymm11, ymm11, ymm6
    vmulpd  ymm13, ymm13, ymm9
    vfmadd231pd ymm0, ymm8, ymm5
    vfmadd231pd ymm1, ymm10, ymm5
    vfmadd231pd ymm2, ymm11, ymm5
    vfmadd231pd ymm3, ymm13, ymm5
ENDIF
    inc     r9
    jnz     next_line
finish:
    vmovapd [r11], ymm0
    vmovapd [r11 + 32], ymm1
    vmovapd [r11 + 64], ymm2
    vmovapd [r11 + 96], ymm3
    RESTORE_XMM 168, 15
    ret
name ENDP
ENDM

FAR_KERNEL specnu_far0_asm, 0
FAR_KERNEL specnu_far4_asm, 4

; rcx y   rdx n (>= 16)   r8 out[2]
; vminpd drops a NaN that is in the accumulator, so NaN is tracked separately in ymm8.
MINMAX_BLOCK MACRO                          ; 16 values at rcx
    vmovupd ymm9, [rcx]                     ; four loads: memory operands would need ten
    vmovupd ymm10, [rcx + 32]
    vmovupd ymm11, [rcx + 64]
    vmovupd ymm12, [rcx + 96]
    vminpd  ymm0, ymm0, ymm9
    vmaxpd  ymm4, ymm4, ymm9
    vminpd  ymm1, ymm1, ymm10
    vmaxpd  ymm5, ymm5, ymm10
    vminpd  ymm2, ymm2, ymm11
    vmaxpd  ymm6, ymm6, ymm11
    vminpd  ymm3, ymm3, ymm12
    vmaxpd  ymm7, ymm7, ymm12
    vcmpunordpd ymm9, ymm9, ymm10
    vcmpunordpd ymm11, ymm11, ymm12
    vorpd   ymm9, ymm9, ymm11
    vorpd   ymm8, ymm8, ymm9
ENDM
specnu_minmax_asm PROC FRAME
    SAVE_XMM 120, 12
    vmovupd ymm0, [rcx]
    vmovapd ymm1, ymm0
    vmovapd ymm2, ymm0
    vmovapd ymm3, ymm0
    vmovapd ymm4, ymm0
    vmovapd ymm5, ymm0
    vmovapd ymm6, ymm0
    vmovapd ymm7, ymm0
    vxorpd  ymm8, ymm8, ymm8
    lea     r9, [rcx + rdx * 8 - 128]       ; last full block; it may overlap the one before
    cmp     rcx, r9
    jae     last_block
    align 16
next_block:
    MINMAX_BLOCK
    add     rcx, 128
    cmp     rcx, r9
    jb      next_block
last_block:
    mov     rcx, r9
    MINMAX_BLOCK
    vminpd  ymm0, ymm0, ymm1
    vminpd  ymm2, ymm2, ymm3
    vminpd  ymm0, ymm0, ymm2
    vmaxpd  ymm4, ymm4, ymm5
    vmaxpd  ymm6, ymm6, ymm7
    vmaxpd  ymm4, ymm4, ymm6
    vmovmskpd eax, ymm8
    vextractf128 xmm1, ymm0, 1
    vextractf128 xmm5, ymm4, 1
    vminpd  xmm0, xmm0, xmm1
    vmaxpd  xmm4, xmm4, xmm5
    vunpckhpd xmm1, xmm0, xmm0
    vunpckhpd xmm5, xmm4, xmm4
    vminsd  xmm0, xmm0, xmm1
    vmaxsd  xmm4, xmm4, xmm5
    test    eax, eax
    jz      store
    vpcmpeqd xmm0, xmm0, xmm0               ; the reduction can lose a NaN as well
    vpsrlq  xmm0, xmm0, 1                   ; positive quiet NaN
    vmovapd xmm4, xmm0
store:
    vmovsd  qword ptr [r8], xmm0
    vmovsd  qword ptr [r8 + 8], xmm4
    RESTORE_XMM 120, 12
    ret
specnu_minmax_asm ENDP

END
