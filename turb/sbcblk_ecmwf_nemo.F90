module sbcblk_ecmwf_python
   use, intrinsic :: iso_c_binding, only : c_int, c_double
   implicit none
   private

   public :: turb_ecmwf_c

   integer, parameter :: wp = c_double

   ! ECMWF / NEMO constants used by turb_ecmwf.
   real(wp), parameter :: grav         = 9.80665_wp
   real(wp), parameter :: vkarmn       = 0.40_wp
   real(wp), parameter :: vkarmn2      = vkarmn * vkarmn
   real(wp), parameter :: rpi          = acos(-1.0_wp)
   real(wp), parameter :: charn0_ecmwf = 0.018_wp
   real(wp), parameter :: zi0          = 1000.0_wp
   real(wp), parameter :: beta0        = 1.0_wp
   real(wp), parameter :: alpha_m      = 0.11_wp
   real(wp), parameter :: alpha_h      = 0.40_wp
   real(wp), parameter :: alpha_q      = 0.62_wp
   real(wp), parameter :: rt0          = 273.15_wp
   real(wp), parameter :: r_dry        = 287.05_wp
   real(wp), parameter :: r_vap        = 461.495_wp
   real(wp), parameter :: rctv0        = r_vap / r_dry - 1.0_wp

   ! NEMO uses a lower bound for transfer coefficients.  Keep it explicit
   ! here so that it can easily be checked against the parent NEMO version.
   real(wp), parameter :: cx_min = 0.1e-3_wp

contains

   subroutine turb_ecmwf_c(nx, ny, niter, z, ts, theta_air, qs, qair, wind, &
                           cd, ch, ce, ub, z0_out) bind(C, name="turb_ecmwf_c")
      !! C-interoperable entry point.
      !!
      !! One time record is processed per call.  All two-dimensional arrays
      !! must be contiguous and have Fortran memory ordering on the Python side.
      !! zt == zu == z everywhere by construction.
      integer(c_int), value, intent(in) :: nx, ny, niter
      real(c_double), intent(in)  :: z(nx, ny)
      real(c_double), intent(in)  :: ts(nx, ny)
      real(c_double), intent(in)  :: theta_air(nx, ny)
      real(c_double), intent(in)  :: qs(nx, ny)
      real(c_double), intent(in)  :: qair(nx, ny)
      real(c_double), intent(in)  :: wind(nx, ny)
      real(c_double), intent(out) :: cd(nx, ny)
      real(c_double), intent(out) :: ch(nx, ny)
      real(c_double), intent(out) :: ce(nx, ny)
      real(c_double), intent(out) :: ub(nx, ny)
      real(c_double), intent(out) :: z0_out(nx, ny)

      call turb_ecmwf_core(nx, ny, niter, z, ts, theta_air, qs, qair, wind, &
                           cd, ch, ce, ub, z0_out)
   end subroutine turb_ecmwf_c


   subroutine turb_ecmwf_core(nx, ny, niter, z, ts, theta_air, qs, qair, wind, &
                              cd, ch, ce, ub, z0_out)
      !! Stand-alone ECMWF bulk transfer-coefficient algorithm extracted from
      !! NEMO sbcblk_algo_ecmwf.F90 for the restricted case zt == zu.
      !!
      !! Deliberately excluded here:
      !!   * vertical adjustment between zt and zu;
      !!   * cool-skin / warm-layer corrections;
      !!   * wave-coupled Charnock parameter.
      integer, intent(in) :: nx, ny, niter
      real(wp), intent(in)  :: z(nx, ny)
      real(wp), intent(in)  :: ts(nx, ny)
      real(wp), intent(in)  :: theta_air(nx, ny)
      real(wp), intent(in)  :: qs(nx, ny)
      real(wp), intent(in)  :: qair(nx, ny)
      real(wp), intent(in)  :: wind(nx, ny)
      real(wp), intent(out) :: cd(nx, ny)
      real(wp), intent(out) :: ch(nx, ny)
      real(wp), intent(out) :: ce(nx, ny)
      real(wp), intent(out) :: ub(nx, ny)
      real(wp), intent(out) :: z0_out(nx, ny)

      integer :: i, j, iter
      real(wp) :: t_air, qa
      real(wp) :: dt, dq
      real(wp) :: nu_air
      real(wp) :: ustar, tstar, qstar
      real(wp) :: linv
      real(wp) :: z0, z0t, z0q
      real(wp) :: fm, fh, fq
      real(wp) :: tmp0, tmp1, tmp2
      real(wp) :: rib
      real(wp) :: zz

      do j = 1, ny
         do i = 1, nx

            zz = max(z(i,j), 1.0e-3_wp)

            ! Same safeguards as the NEMO routine.
            t_air  = max(theta_air(i,j), 180.0_wp)
            qa     = max(qair(i,j), 1.0e-6_wp)

            dt = t_air - ts(i,j)
            dt = sign(max(abs(dt), 1.0e-6_wp), dt)

            dq = qa - qs(i,j)
            dq = sign(max(abs(dq), 1.0e-9_wp), dq)

            nu_air = visc_air(t_air)

            ! Initial gustiness contribution.
            ub(i,j) = sqrt(wind(i,j)*wind(i,j) + 0.5_wp*0.5_wp)

            ! Initial roughness / u* guess from the original NEMO code.
            tmp0 = log(zz * 10000.0_wp)
            tmp1 = log(10.0_wp * 10000.0_wp)
            ustar = 0.035_wp * ub(i,j) * tmp1 / tmp0

            z0 = charn0_ecmwf * ustar*ustar / grav + 0.11_wp * nu_air / ustar
            z0 = min(max(abs(z0), 1.0e-9_wp), 1.0_wp)

            z0t = 1.0_wp / (0.1_wp * exp(vkarmn / (0.00115_wp / (vkarmn/tmp1))))
            z0t = min(max(abs(z0t), 1.0e-9_wp), 1.0_wp)

            cd(i,j) = max((vkarmn/tmp0)**2, cx_min)

            tmp0 = vkarmn2 / log(zz/z0t) / cd(i,j)
            rib  = ri_bulk(zz, ts(i,j), t_air, qs(i,j), qa, ub(i,j))

            ! First estimate of zeta = z/L.
            tmp1 = 0.5_wp + sign(0.5_wp, rib)
            fh = (1.0_wp - tmp1) * tmp0*rib / &
                 (1.0_wp - rib*zi0*0.004_wp*beta0**3/zz) &
                 + tmp1 * (tmp0*rib + 3.0_wp*rib*rib)

            ! First turbulent scales.
            tmp0  = vkarmn / (log(zz/z0t) - psi_h_ecmwf(fh))
            ustar = max(ub(i,j)*vkarmn / &
                         (log(zz) - log(z0) - psi_m_ecmwf(fh)), 1.0e-9_wp)
            tstar = dt * tmp0
            qstar = dq * tmp0

            ! Initial inverse Obukhov length.
            linv = one_on_l(t_air, qa, ustar, tstar, qstar)

            tmp0 = zz * linv
            fm = log(zz) - log(z0)  - psi_m_ecmwf(tmp0) + psi_m_ecmwf(z0*linv)
            fh = log(zz) - log(z0t) - psi_h_ecmwf(tmp0) + psi_h_ecmwf(z0t*linv)

            do iter = 1, max(niter, 0)

               rib = ri_bulk(zz, ts(i,j), t_air, qs(i,j), qa, ub(i,j))

               linv = rib * fm*fm / fh / zz
               linv = sign(min(abs(linv), 200.0_wp), linv)

               fm = log(zz) - log(z0) - psi_m_ecmwf(zz*linv) &
                    + psi_m_ecmwf(z0*linv)

               ustar = ub(i,j) * vkarmn / fm
               tmp2  = ustar * ustar
               tmp1  = nu_air / ustar

               ! Fixed ECMWF Charnock branch (no wave coupling).
               z0  = min(abs(alpha_m*tmp1 + charn0_ecmwf*tmp2/grav), 0.001_wp)
               z0t = min(abs(alpha_h*tmp1), 0.001_wp)
               z0q = min(abs(alpha_q*tmp1), 0.001_wp)

               ! Convective gustiness; active only for unstable conditions.
               tmp2 = beta0*beta0*tmp2 * &
                      (max(-zi0*linv/vkarmn, 0.0_wp))**(2.0_wp/3.0_wp)
               ub(i,j) = max(sqrt(wind(i,j)*wind(i,j) + tmp2), 0.2_wp)

               tmp0 = zz * linv
               fm = log(zz) - log(z0)  - psi_m_ecmwf(tmp0) + psi_m_ecmwf(z0*linv)
               fh = log(zz) - log(z0t) - psi_h_ecmwf(tmp0) + psi_h_ecmwf(z0t*linv)
            end do

            cd(i,j) = max(vkarmn2/(fm*fm), cx_min)
            ch(i,j) = max(vkarmn2/(fm*fh), cx_min)

            fq = log(zz/z0q) - psi_h_ecmwf(zz*linv) + psi_h_ecmwf(z0q*linv)
            ce(i,j) = max(vkarmn2/(fm*fq), cx_min)

            ! Return the final aerodynamic roughness length actually used
            ! by the converged ECMWF bulk iteration.
            z0_out(i,j) = z0

         end do
      end do
   end subroutine turb_ecmwf_core


   pure real(wp) function psi_m_ecmwf(zeta) result(psi)
      real(wp), intent(in) :: zeta
      real(wp) :: za, x2, x, tmp, c

      c  = 5.0_wp / 0.35_wp
      za = min(zeta, 5.0_wp)

      if (za < 0.0_wp) then
         x2  = sqrt(abs(1.0_wp - 16.0_wp*za))
         x   = sqrt(x2)
         tmp = 1.0_wp + x
         psi = log(0.125_wp*tmp*tmp*(1.0_wp + x2)) &
               - 2.0_wp*atan(x) + 0.5_wp*rpi
      else
         psi = -2.0_wp/3.0_wp*(za - c)*exp(-0.35_wp*za) &
               - za - 2.0_wp/3.0_wp*c
      end if
   end function psi_m_ecmwf


   pure real(wp) function psi_h_ecmwf(zeta) result(psi)
      real(wp), intent(in) :: zeta
      real(wp) :: za, x2, c

      c  = 5.0_wp / 0.35_wp
      za = min(zeta, 5.0_wp)

      if (za < 0.0_wp) then
         x2  = sqrt(abs(1.0_wp - 16.0_wp*za))
         psi = 2.0_wp * log(0.5_wp*(1.0_wp + x2))
      else
         psi = -2.0_wp/3.0_wp*(za - c)*exp(-0.35_wp*za) &
               - abs(1.0_wp + 2.0_wp/3.0_wp*za)**1.5_wp &
               - 2.0_wp/3.0_wp*c + 1.0_wp
      end if
   end function psi_h_ecmwf


   pure real(wp) function virtual_theta(theta, q) result(theta_v)
      real(wp), intent(in) :: theta, q
      theta_v = theta * (1.0_wp + rctv0*q)
   end function virtual_theta


   pure real(wp) function ri_bulk(z, ts, theta_air, qs, qair, ubulk) result(rib)
      !! Bulk Richardson number consistent with the virtual-temperature form
      !! used by AeroBulk/NEMO bulk algorithms.
      real(wp), intent(in) :: z, ts, theta_air, qs, qair, ubulk
      real(wp) :: theta_v_air, theta_v_sfc

      theta_v_air = virtual_theta(theta_air, qair)
      theta_v_sfc = virtual_theta(ts, qs)

      rib = grav * (theta_v_air - theta_v_sfc) * z / &
            (theta_v_air * ubulk * ubulk)
   end function ri_bulk


   pure real(wp) function one_on_l(theta_air, qair, ustar, tstar, qstar) result(linv)
      !! Exact scalar form of sbc_phy::One_on_L for this stand-alone module.
      real(wp), intent(in) :: theta_air, qair, ustar, tstar, qstar
      real(wp) :: zqa

      zqa = 1.0_wp + rctv0*qair
      linv = grav*vkarmn*(tstar*zqa + rctv0*theta_air*qstar) / &
             max(ustar*ustar*theta_air*zqa, 1.0e-9_wp)
      linv = sign(min(abs(linv), 200.0_wp), linv)
   end function one_on_l


   pure real(wp) function visc_air(theta) result(nu)
      !! Kinematic viscosity of air [m2/s].
      !! Polynomial used in AeroBulk/NEMO marine-boundary-layer utilities.
      real(wp), intent(in) :: theta
      real(wp) :: tc

      tc = theta - rt0
      nu = 1.326e-5_wp * (1.0_wp + 6.542e-3_wp*tc &
           + 8.301e-6_wp*tc*tc - 4.84e-9_wp*tc*tc*tc)
   end function visc_air

end module sbcblk_ecmwf_python
