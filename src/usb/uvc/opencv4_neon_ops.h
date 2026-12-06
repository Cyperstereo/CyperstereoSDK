#ifndef CYPERSTEREO_OPENCV4_NEON_OPS_H_
#define CYPERSTEREO_OPENCV4_NEON_OPS_H_

// OpenCV 3.4's NEON universal intrinsics overload + - * & | ^ ~ << >> and
// the comparisons. OpenCV 4 replaced those with v_add / v_mul / v_and / ...
// and the ISP in cyperstereo_api.h is written against the 3.4 operators.
// The functions below have the same saturating / shift behavior.

namespace cv {
CV_CPU_OPTIMIZATION_HAL_NAMESPACE_BEGIN

#define CYPER_NEON_ARITH(T)                                      \
  inline T operator+(const T& a, const T& b) { return v_add(a, b); } \
  inline T operator-(const T& a, const T& b) { return v_sub(a, b); } \
  inline T operator*(const T& a, const T& b) { return v_mul(a, b); } \
  inline T& operator+=(T& a, const T& b) { return a = a + b; }   \
  inline T& operator-=(T& a, const T& b) { return a = a - b; }   \
  inline T& operator*=(T& a, const T& b) { return a = a * b; }

#define CYPER_NEON_BITS(T)                                       \
  inline T operator&(const T& a, const T& b) { return v_and(a, b); } \
  inline T operator|(const T& a, const T& b) { return v_or(a, b); }  \
  inline T operator^(const T& a, const T& b) { return v_xor(a, b); } \
  inline T operator~(const T& a) { return v_not(a); }            \
  inline T& operator&=(T& a, const T& b) { return a = a & b; }   \
  inline T& operator|=(T& a, const T& b) { return a = a | b; }   \
  inline T& operator^=(T& a, const T& b) { return a = a ^ b; }

#define CYPER_NEON_CMP(T)                                        \
  inline T operator==(const T& a, const T& b) { return v_eq(a, b); } \
  inline T operator!=(const T& a, const T& b) { return v_ne(a, b); } \
  inline T operator<(const T& a, const T& b) { return v_lt(a, b); }  \
  inline T operator>(const T& a, const T& b) { return v_gt(a, b); }  \
  inline T operator<=(const T& a, const T& b) { return v_le(a, b); } \
  inline T operator>=(const T& a, const T& b) { return v_ge(a, b); }

#define CYPER_NEON_SHIFT(T)                                      \
  inline T operator<<(const T& a, int n) { return v_shl(a, n); } \
  inline T operator>>(const T& a, int n) { return v_shr(a, n); }

#define CYPER_NEON_VEC(T) \
  CYPER_NEON_ARITH(T)     \
  CYPER_NEON_BITS(T)      \
  CYPER_NEON_CMP(T)       \
  CYPER_NEON_SHIFT(T)

CYPER_NEON_VEC(v_uint8x16)
CYPER_NEON_VEC(v_int8x16)
CYPER_NEON_VEC(v_uint16x8)
CYPER_NEON_VEC(v_int16x8)
CYPER_NEON_VEC(v_uint32x4)
CYPER_NEON_VEC(v_int32x4)
CYPER_NEON_ARITH(v_float32x4)
CYPER_NEON_BITS(v_float32x4)
CYPER_NEON_CMP(v_float32x4)

inline v_float32x4 operator/(const v_float32x4& a, const v_float32x4& b) {
  return v_div(a, b);
}
inline v_float32x4& operator/=(v_float32x4& a, const v_float32x4& b) {
  return a = a / b;
}

#undef CYPER_NEON_VEC
#undef CYPER_NEON_SHIFT
#undef CYPER_NEON_CMP
#undef CYPER_NEON_BITS
#undef CYPER_NEON_ARITH

CV_CPU_OPTIMIZATION_HAL_NAMESPACE_END
}  // namespace cv

#endif
