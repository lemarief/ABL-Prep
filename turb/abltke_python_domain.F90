module abltke_python
   use, intrinsic :: iso_c_binding, only : c_int, c_double
   implicit none
   private

   public :: abl_tke_config_c, abl_tke_step_domain_c

   real(c_double), parameter :: grav     = 9.80665d0
   real(c_double), parameter :: tke_min  = 1.0d-6
   real(c_double), parameter :: avm_bak  = 1.0d-4
   real(c_double), parameter :: avt_bak  = 1.0d-5
   real(c_double), parameter :: itvref   = 1.0d0 / 288.0d0
   real(c_double), parameter :: rn_phimax = (1.0d0 - 2.2d0) / 2.2d0
   real(c_double), parameter :: rsmall    = 1.0d-20

   integer(c_int), save :: nn_amxl = 1
   real(c_double), save :: rdt_abl = 60.0d0
   real(c_double), save :: rn_Ceps = 0.0d0
   real(c_double), save :: rn_Cm   = 0.0d0
   real(c_double), save :: rn_Ct   = 0.0d0
   real(c_double), save :: rn_Rod  = 0.0d0
   real(c_double), save :: rn_Ce   = 0.0d0
   real(c_double), save :: rn_Sch  = 0.0d0
   real(c_double), save :: rn_Esfc = 0.0d0
   real(c_double), save :: rn_Lsfc = 0.0d0
   real(c_double), save :: mxl_min = 0.0d0
   real(c_double), save :: rn_Ric  = 0.0d0
   real(c_double), save :: rctv0   = 0.0d0

contains

   subroutine abl_tke_config_c(p_nn_amxl, p_dt, p_Ceps, p_Cm, p_Ct, p_Ce, p_Rod, p_Ric, &
                               p_rctv0, p_vkarmn) bind(C, name='abl_tke_config_c')
      integer(c_int), value :: p_nn_amxl
      real(c_double), value :: p_dt, p_Ceps, p_Cm, p_Ct, p_Ce, p_Rod, p_Ric
      real(c_double), value :: p_rctv0, p_vkarmn

      nn_amxl = p_nn_amxl
      rdt_abl = p_dt
      rn_Ceps = p_Ceps
      rn_Cm   = p_Cm
      rn_Ct   = p_Ct
      rn_Ce   = p_Ce
      rn_Rod  = p_Rod
      rn_Ric  = p_Ric
      rctv0   = p_rctv0

      ! Same initialization as sbc_abl_init in NEMO/ABL.
      rn_Sch  = rn_Ce / rn_Cm
      mxl_min = (avm_bak / rn_Cm) / sqrt(tke_min)
      rn_Esfc = 1.0d0 / sqrt(rn_Cm * rn_Ceps)
      rn_Lsfc = p_vkarmn * sqrt(sqrt(rn_Cm * rn_Ceps)) / rn_Cm
   end subroutine abl_tke_config_c



   subroutine abl_tke_step_domain_c(nz, nx, ny, u, v, theta, qv, ustar2, z0, e3w, ghw, &
                                    tke, avm, avt, mxlm, mxld) &
                                    bind(C, name='abl_tke_step_domain_c')
      integer(c_int), value :: nz, nx, ny

      ! Vertical index is first: each atmospheric column (:,i,j) is contiguous.
      real(c_double), intent(in)    :: u(nz,nx,ny), v(nz,nx,ny)
      real(c_double), intent(in)    :: theta(nz,nx,ny), qv(nz,nx,ny)
      real(c_double), intent(in)    :: ustar2(nx,ny), z0(nx,ny)
      real(c_double), intent(in)    :: e3w(nz), ghw(nz)
      real(c_double), intent(inout) :: tke(nz,nx,ny)
      real(c_double), intent(inout) :: avm(nz,nx,ny), avt(nz,nx,ny)
      real(c_double), intent(inout) :: mxlm(nz,nx,ny), mxld(nz,nx,ny)

      real(c_double) :: tke_new(nz)
      integer :: i, j

      !$omp parallel do collapse(2) default(shared) private(i,j,tke_new) schedule(static)
      do j = 1, ny
         do i = 1, nx
            call abl_tke_step_1d(nz, u(:,i,j), v(:,i,j), theta(:,i,j), qv(:,i,j), &
                                 tke(:,i,j), e3w, ghw, ustar2(i,j), z0(i,j),       &
                                 avm(:,i,j), avt(:,i,j), mxlm(:,i,j), mxld(:,i,j), &
                                 tke_new)
            tke(:,i,j) = tke_new
         end do
      end do
      !$omp end parallel do
   end subroutine abl_tke_step_domain_c


   subroutine abl_tke_step_1d(nlev, u, v, theta, qv, tke_n, e3w, ghw, ustar2, z0, &
                                avm, avt, mxlm, mxld, tke_np1)
      integer, intent(in) :: nlev
      real(c_double), intent(in)    :: u(nlev), v(nlev), theta(nlev), qv(nlev)
      real(c_double), intent(in)    :: tke_n(nlev), e3w(nlev), ghw(nlev)
      real(c_double), intent(in)    :: ustar2, z0
      real(c_double), intent(inout) :: avm(nlev), avt(nlev), mxlm(nlev), mxld(nlev)
      real(c_double), intent(out)   :: tke_np1(nlev)

      real(c_double) :: sh2(nlev), bn2(nlev)
      integer :: k
      real(c_double) :: inv_dz, inv_dz2, dth, dthq, phiz, coeff

      if (nlev < 3) then
         tke_np1 = tke_n
         return
      end if

      do k = 2, nlev-1
         inv_dz  = 1.0d0 / e3w(k)
         inv_dz2 = inv_dz * inv_dz
         sh2(k) = inv_dz2 * ((u(k+1)-u(k))**2 + (v(k+1)-v(k))**2)
         dth  = theta(k+1) - theta(k)
         dthq = theta(k+1)*qv(k+1) - theta(k)*qv(k)
         bn2(k) = grav * itvref * inv_dz * (dth + rctv0*dthq)
      end do
      sh2(1)    = sh2(2)
      bn2(1)    = bn2(2)
      sh2(nlev) = sh2(nlev-1)
      bn2(nlev) = bn2(nlev-1)

      call vdiff_tke_1d(nlev, tke_n, sh2, bn2, ustar2, avm, avt, mxld, e3w, tke_np1)

      select case (nn_amxl)
      case (0)
         call mxl_d80_1d(nlev, z0, bn2, tke_np1, ghw, mxlm, mxld)
      case (1)
         call mxl_d80_sh_1d(nlev, z0, bn2, sh2, tke_np1, ghw, mxlm, mxld)
      case (2)
         call mxl_bl89_1d(nlev, z0, bn2, tke_np1, ghw, e3w, mxlm, mxld)
      case (3)
         call mxl_rod17_1d(nlev, z0, bn2, sh2, tke_np1, ghw, e3w, mxlm, mxld)
      case default
         call mxl_d80_sh_1d(nlev, z0, bn2, sh2, tke_np1, ghw, mxlm, mxld)
      end select

      do k = 1, nlev
         coeff = max(rn_phimax, rn_Ric*mxlm(k)*mxld(k)*max(bn2(k), rsmall)/max(tke_np1(k),tke_min))
         phiz  = 1.0d0 / (1.0d0 + coeff)
         coeff = mxlm(k) * sqrt(max(tke_np1(k),tke_min))
         avm(k) = max(rn_Cm * coeff, avm_bak)
         avt(k) = max(rn_Ct * coeff * phiz, avt_bak)
      end do
   end subroutine abl_tke_step_1d


   subroutine vdiff_tke_1d(n, tke_n, sh2, bn2, ustar2, avm, avt, mxld, e3w, tke_np1)
      integer, intent(in) :: n
      real(c_double), intent(in) :: tke_n(n), sh2(n), bn2(n), avm(n), avt(n), mxld(n), e3w(n)
      real(c_double), intent(in) :: ustar2
      real(c_double), intent(out) :: tke_np1(n)
      real(c_double) :: a(n), b(n), c(n), cf(n)
      real(c_double) :: prod, prodmin, eps, sfc, topv, fac
      integer :: k

      do k = 2, n-1
         prod = avm(k)*sh2(k) - avt(k)*bn2(k)
         eps  = rn_Ceps * sqrt(max(tke_n(k),tke_min)) / max(mxld(k),mxl_min)
         prodmin = (tke_min-tke_n(k))/rdt_abl + eps*tke_min
         prod = max(prod, prodmin)
         a(k) = -0.5d0*rdt_abl*rn_Sch*(avm(k)+avm(k-1))/e3w(k)
         c(k) = -0.5d0*rdt_abl*rn_Sch*(avm(k)+avm(k+1))/e3w(k+1)
         b(k) = e3w(k)*(1.0d0+rdt_abl*eps) - a(k) - c(k)
         tke_np1(k) = e3w(k)*(tke_n(k)+rdt_abl*prod)
      end do

      sfc = max(rn_Esfc*ustar2, tke_min)
      topv = tke_min
      a(1)=0.0d0; c(1)=0.0d0; b(1)=1.0d0; tke_np1(1)=sfc
      a(n)=0.0d0; c(n)=0.0d0; b(n)=1.0d0; tke_np1(n)=topv

      fac = 1.0d0/b(1)
      cf(1) = -fac*c(1)
      tke_np1(1) = fac*tke_np1(1)
      do k = 2, n
         fac = 1.0d0/(b(k)+a(k)*cf(k-1))
         cf(k) = -fac*c(k)
         tke_np1(k) = fac*(tke_np1(k)-a(k)*tke_np1(k-1))
      end do
      do k = n-1, 1, -1
         tke_np1(k) = tke_np1(k) + cf(k)*tke_np1(k+1)
      end do
   end subroutine vdiff_tke_1d


   subroutine mxl_d80_1d(n, z0, bn2, tke, ghw, mxlm, mxld)
      integer, intent(in) :: n
      real(c_double), intent(in) :: z0, bn2(n), tke(n), ghw(n)
      real(c_double), intent(out) :: mxlm(n), mxld(n)
      real(c_double) :: ldown(n), lup(n), buoy, val
      integer :: k

      mxld(1)=mxl_min; mxld(n)=mxl_min
      mxlm(1)=mxl_min; mxlm(n)=mxl_min
      ldown(1)=z0*rn_Lsfc; lup(n)=mxl_min
      do k=2,n-1
         buoy=max(bn2(k),rsmall)
         mxlm(k)=max(mxl_min,sqrt(2.0d0*max(tke(k),tke_min)/buoy))
      end do
      do k=n-1,1,-1
         lup(k)=min(lup(k+1)+(ghw(k+1)-ghw(k)),mxlm(k))
      end do
      do k=2,n
         ldown(k)=min(ldown(k-1)+(ghw(k)-ghw(k-1)),mxlm(k))
      end do
      do k=1,n
         val=sqrt(max(ldown(k),mxl_min)*max(lup(k),mxl_min))
         mxld(k)=max(val,mxl_min)
         mxlm(k)=max(min(ldown(k),lup(k)),mxl_min)
      end do
   end subroutine mxl_d80_1d


   subroutine mxl_d80_sh_1d(n, z0, bn2, sh2, tke, ghw, mxlm, mxld)
      integer, intent(in) :: n
      real(c_double), intent(in) :: z0, bn2(n), sh2(n), tke(n), ghw(n)
      real(c_double), intent(out) :: mxlm(n), mxld(n)
      real(c_double) :: ldown(n), lup(n), buoy, val, disc
      integer :: k

      val=z0*rn_Lsfc
      mxld(1)=val; mxlm(1)=val; ldown(1)=val
      mxld(n)=mxl_min; mxlm(n)=mxl_min; lup(n)=mxl_min
      do k=2,n-1
         buoy=max(bn2(k),rsmall)
         disc=rn_Rod*rn_Rod*sh2(k)*sh2(k)+2.0d0*buoy
         val=2.0d0*sqrt(max(tke(k),tke_min))/(rn_Rod*sh2(k)+sqrt(max(disc,0.0d0)))
         mxlm(k)=max(mxl_min,val)
      end do
      do k=n-1,1,-1
         lup(k)=min(lup(k+1)+(ghw(k+1)-ghw(k)),mxlm(k))
      end do
      do k=2,n
         ldown(k)=min(ldown(k-1)+(ghw(k)-ghw(k-1)),mxlm(k))
      end do
      do k=1,n
         val=sqrt(max(ldown(k),mxl_min)*max(lup(k),mxl_min))
         mxld(k)=max(val,mxl_min)
         mxlm(k)=max(min(ldown(k),lup(k)),mxl_min)
      end do
   end subroutine mxl_d80_sh_1d


   subroutine mxl_bl89_1d(n, z0, bn2, tke, ghw, e3w, mxlm, mxld)
      integer, intent(in) :: n
      real(c_double), intent(in) :: z0, bn2(n), tke(n), ghw(n), e3w(n)
      real(c_double), intent(out) :: mxlm(n), mxld(n)
      real(c_double) :: ldown(n), lup(n), cf(n), buoy1, buoy2, val
      logical :: found
      integer :: k, ku, kd

      val=z0*rn_Lsfc
      ldown(1)=val; lup(1)=val; ldown(n)=mxl_min; lup(n)=mxl_min
      do k=2,n-1
         lup(k)=ghw(n)-ghw(k)
         ldown(k)=ghw(k)-ghw(1)
      end do
      do k=2,n-1
         cf=0.0d0; cf(k)=-max(tke(k),tke_min); found=.false.
         do ku=k+1,n-1
            buoy1=max(bn2(ku),rsmall); buoy2=max(bn2(ku-1),rsmall)
            cf(ku)=cf(ku-1)+0.25d0*(e3w(ku)+e3w(ku-1))* &
                 (buoy1*(ghw(ku)-ghw(k))+buoy2*(ghw(ku-1)-ghw(k)))
            if ((.not.found) .and. cf(ku)*cf(ku-1)<=0.0d0) then
               lup(k)=ghw(ku)-ghw(k); found=.true.
            end if
         end do
         cf=0.0d0; cf(k)=-max(tke(k),tke_min); found=.false.
         do kd=k-1,1,-1
            buoy1=max(bn2(kd+1),rsmall); buoy2=max(bn2(kd),rsmall)
            cf(kd)=cf(kd+1)+0.25d0*(e3w(kd+1)+e3w(kd))* &
                 (buoy1*(ghw(k)-ghw(kd+1))+buoy2*(ghw(k)-ghw(kd)))
            if ((.not.found) .and. cf(kd)*cf(kd+1)<=0.0d0) then
               ldown(k)=ghw(k)-ghw(kd); found=.true.
            end if
         end do
      end do
      do k=1,n
         val=sqrt(max(ldown(k),mxl_min)*max(lup(k),mxl_min))
         mxld(k)=max(val,mxl_min)
         mxlm(k)=max(min(ldown(k),lup(k)),mxl_min)
      end do
   end subroutine mxl_bl89_1d


   subroutine mxl_rod17_1d(n, z0, bn2, sh2, tke, ghw, e3w, mxlm, mxld)
      integer, intent(in) :: n
      real(c_double), intent(in) :: z0, bn2(n), sh2(n), tke(n), ghw(n), e3w(n)
      real(c_double), intent(out) :: mxlm(n), mxld(n)
      real(c_double) :: ldown(n), lup(n), cf(n), buoy1, buoy2, val
      logical :: found
      integer :: k, ku, kd

      val=z0*rn_Lsfc
      ldown(1)=val; lup(1)=val; ldown(n)=mxl_min; lup(n)=mxl_min
      do k=2,n-1
         lup(k)=ghw(n)-ghw(k)
         ldown(k)=ghw(k)-ghw(1)
      end do
      do k=2,n-1
         cf=0.0d0; cf(k)=-max(tke(k),tke_min); found=.false.
         do ku=k+1,n-1
            buoy1=max(bn2(ku),rsmall); buoy2=max(bn2(ku-1),rsmall)
            cf(ku)=cf(ku-1)+0.25d0*(e3w(ku)+e3w(ku-1))* &
                 (buoy1*(ghw(ku)-ghw(k))+buoy2*(ghw(ku-1)-ghw(k))) + &
                 0.25d0*(e3w(ku)+e3w(ku-1))*rn_Rod* &
                 (sqrt(max(tke(ku),tke_min))*sh2(ku)+sqrt(max(tke(ku-1),tke_min))*sh2(ku-1))
            if ((.not.found) .and. cf(ku)*cf(ku-1)<=0.0d0) then
               lup(k)=ghw(ku)-ghw(k); found=.true.
            end if
         end do
         cf=0.0d0; cf(k)=-max(tke(k),tke_min); found=.false.
         do kd=k-1,1,-1
            buoy1=max(bn2(kd+1),rsmall); buoy2=max(bn2(kd),rsmall)
            cf(kd)=cf(kd+1)+0.25d0*(e3w(kd+1)+e3w(kd))* &
                 (buoy1*(ghw(k)-ghw(kd+1))+buoy2*(ghw(k)-ghw(kd))) + &
                 0.25d0*(e3w(kd+1)+e3w(kd))*rn_Rod* &
                 (sqrt(max(tke(kd+1),tke_min))*sh2(kd+1)+sqrt(max(tke(kd),tke_min))*sh2(kd))
            if ((.not.found) .and. cf(kd)*cf(kd+1)<=0.0d0) then
               ldown(k)=ghw(k)-ghw(kd); found=.true.
            end if
         end do
      end do
      do k=1,n
         val=sqrt(max(ldown(k),mxl_min)*max(lup(k),mxl_min))
         mxld(k)=max(val,mxl_min)
         mxlm(k)=max(min(ldown(k),lup(k)),mxl_min)
      end do
   end subroutine mxl_rod17_1d




end module abltke_python
